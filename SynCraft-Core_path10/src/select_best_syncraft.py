#!/usr/bin/env python3
"""
Select the best edited molecule per original from SynCraft jsonl outputs.

Function:
1) Load jsonl containing original SMILES + edited_smiles (ideally *_applied.jsonl).
2) Drop fragmented products (multiple disconnected components).
3) Compute ECFP4 (Morgan r=2) Tanimoto similarity between original and edited.
4) Compute Ertl SA score if available (RDKit Contrib SA_Score: sascorer.py + fpscores.pkl.gz),
   otherwise use existing sa_score fields if present.
5) For each original molecule, select the candidate with:
   - highest similarity, then
   - lowest SA score, then
   - lowest heavy atom count (tie-breaker)
6) Write a new *_selected.jsonl with extra "selection" field.

Usage:
  python select_best_synraft.py --in MYSET_deepseek_applied.jsonl --out MYSET_deepseek_selected.jsonl
"""

from __future__ import annotations
import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs


def _find_sa_scorer(sa_dir: Optional[str] = None):
    """Return sa(mol)->float if SA_Score is available, else None."""
    candidates: List[str] = []
    if sa_dir:
        candidates.append(sa_dir)
    candidates.append(os.path.dirname(os.path.abspath(__file__)))

    # Try import if installed
    try:
        import sascorer  # type: ignore
        return lambda m: float(sascorer.calculateScore(m))
    except Exception:
        pass

    # Try local files
    for d in candidates:
        sascorer_py = os.path.join(d, "sascorer.py")
        fps = os.path.join(d, "fpscores.pkl.gz")
        if os.path.exists(sascorer_py) and os.path.exists(fps):
            sys.path.insert(0, d)
            try:
                import sascorer  # type: ignore
                return lambda m: float(sascorer.calculateScore(m))
            except Exception:
                continue
    return None


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception as e:
                raise RuntimeError(f"Bad JSON at line {line_no} in {path}: {e}")


def _get_smiles_fields(rec: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    orig = (
        rec.get("smiles")
        or rec.get("source_smiles")
        or rec.get("source")
        or rec.get("input_smiles")
        or rec.get("original_smiles")
    )
    edited = (
        rec.get("edited_smiles")
        or rec.get("product_smiles")
        or rec.get("edited")
        or rec.get("output_smiles")
        or rec.get("new_smiles")
    )
    return orig, edited


def _get_group_key(rec: Dict[str, Any], orig_smiles: str) -> str:
    return str(rec.get("mol_id") or rec.get("id") or rec.get("name") or orig_smiles)


def _is_fragmented(mol: Chem.Mol) -> Tuple[bool, int]:
    frags = Chem.GetMolFrags(mol, asMols=False, sanitizeFrags=False)
    return (len(frags) > 1), len(frags)


def _ecfp4_fp(mol: Chem.Mol, n_bits: int = 2048):
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)


def _tanimoto(fp1, fp2) -> float:
    return float(DataStructs.TanimotoSimilarity(fp1, fp2))


def _existing_sa(rec: Dict[str, Any]) -> Optional[float]:
    for k in ("sa_score", "SA", "SAscore", "sa", "sascore", "synthetic_accessibility"):
        if k in rec and rec[k] is not None:
            try:
                return float(rec[k])
            except Exception:
                continue
    return None


@dataclass
class Candidate:
    group: str
    pass_id: Optional[int]
    orig_smiles: str
    edited_smiles: str
    similarity: float
    sa: Optional[float]
    n_frags: int
    heavy_atoms: int
    rec: Dict[str, Any]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input jsonl (ideally *_applied.jsonl with edited_smiles)")
    ap.add_argument("--out", dest="out", required=True, help="Output jsonl for selected candidates")
    ap.add_argument("--sa-dir", dest="sa_dir", default=None, help="Folder containing sascorer.py and fpscores.pkl.gz")
    ap.add_argument("--min-sim", dest="min_sim", type=float, default=0.0, help="Minimum similarity to keep a candidate")
    ap.add_argument("--n-bits", dest="n_bits", type=int, default=2048, help="Fingerprint size")
    args = ap.parse_args()

    sa_fn = _find_sa_scorer(args.sa_dir)
    if sa_fn is None:
        print(
            "[WARN] SA scorer not found. Will use existing 'sa_score' fields if present; otherwise SA will be null.\n"
            "       To enable Ertl SA score: place sascorer.py + fpscores.pkl.gz next to this script or pass --sa-dir.",
            file=sys.stderr,
        )

    orig_fp_cache: Dict[str, Any] = {}
    candidates_by_group: Dict[str, List[Candidate]] = defaultdict(list)

    stats = {
        "total_lines": 0,
        "missing_smiles": 0,
        "missing_edited": 0,
        "parse_fail": 0,
        "apply_failed": 0,
        "fragmented": 0,
        "kept": 0,
    }

    for rec in iter_jsonl(args.inp):
        stats["total_lines"] += 1

        # skip apply failures
        if "apply_status" in rec and rec["apply_status"] not in (True, "True", 1):
            stats["apply_failed"] += 1
            continue

        orig_smiles, edited_smiles = _get_smiles_fields(rec)
        if not orig_smiles:
            stats["missing_smiles"] += 1
            continue
        if not edited_smiles:
            stats["missing_edited"] += 1
            continue

        mol_o = Chem.MolFromSmiles(orig_smiles)
        mol_e = Chem.MolFromSmiles(edited_smiles)
        if mol_o is None or mol_e is None:
            stats["parse_fail"] += 1
            continue

        group = _get_group_key(rec, orig_smiles)
        if group not in orig_fp_cache:
            orig_fp_cache[group] = _ecfp4_fp(mol_o, n_bits=args.n_bits)

        sim = _tanimoto(orig_fp_cache[group], _ecfp4_fp(mol_e, n_bits=args.n_bits))
        if sim < args.min_sim:
            continue

        fragmented, n_frags = _is_fragmented(mol_e)
        if fragmented:
            stats["fragmented"] += 1
            continue

        sa = _existing_sa(rec)
        if sa is None and sa_fn is not None:
            try:
                sa = float(sa_fn(mol_e))
            except Exception:
                sa = None

        cand = Candidate(
            group=group,
            pass_id=int(rec.get("pass_id")) if rec.get("pass_id") is not None else None,
            orig_smiles=orig_smiles,
            edited_smiles=edited_smiles,
            similarity=sim,
            sa=sa,
            n_frags=n_frags,
            heavy_atoms=mol_e.GetNumHeavyAtoms(),
            rec=rec,
        )
        candidates_by_group[group].append(cand)
        stats["kept"] += 1

    # select best per group: max sim, then min SA, then min heavy atoms
    selected: List[Candidate] = []
    for group, cands in candidates_by_group.items():
        def key(c: Candidate):
            sa_val = c.sa if c.sa is not None else float("inf")
            return (-c.similarity, sa_val, c.heavy_atoms)
        selected.append(sorted(cands, key=key)[0])

    with open(args.out, "w", encoding="utf-8") as w:
        for c in selected:
            out_rec = dict(c.rec)
            out_rec["selection"] = {
                "similarity_ecfp4": c.similarity,
                "sa_score": c.sa,
                "n_fragments": c.n_frags,
                "heavy_atoms": c.heavy_atoms,
                "rule": "max similarity, then min SA, then min heavy atoms",
            }
            w.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

    print("=== Selection summary ===")
    for k, v in stats.items():
        print(f"{k}: {v}")
    print(f"groups_with_candidates: {len(candidates_by_group)}")
    print(f"selected: {len(selected)}")


if __name__ == "__main__":
    main()
