#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Apply SynCraft edit sequences (from *_deepseek.jsonl / *_gemini.jsonl) to the original SMILES,
and export "repaired" (edited) SMILES.

Why you saw apply_ok=0:
- src/utils.py::reconstruct_from_sequence() returns an RDKit Mol + a SMILES string.
- That returned SMILES can be *non-RDKit-parseable* when aromatic flags are inconsistent
  (e.g., "c(ccccO)" without ring closures).
- If you re-parse that SMILES with Chem.MolFromSmiles(), RDKit prints errors like:
  "non-ring atom marked aromatic", "Can't kekulize mol", "Explicit valence ...".
So this script canonicalizes from the returned Mol (not by re-parsing the raw SMILES),
and uses a best-effort "de-aromatize + kekule" fallback to make a valid SMILES.

Run from repo root (recommended):
  conda activate syncraft
  python scripts/apply_edits_from_jsonl_fixed.py \
      --input src/MYSET_deepseek.jsonl \
      --output src/MYSET_deepseek_applied.jsonl \
      --smiles-out src/MYSET_deepseek_edited.smi \
      --keep-failed

It also works if you put the script under src/ and run inside src/.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from rdkit import Chem
from rdkit import RDLogger

# (Optional) mute RDKit warnings to keep logs clean
RDLogger.DisableLog("rdApp.*")


def find_repo_root(start: Path) -> Path:
    """Walk upwards until we find src/utils.py"""
    for p in [start.resolve()] + list(start.resolve().parents):
        if (p / "src" / "utils.py").exists():
            return p
    raise FileNotFoundError("Could not find repo root containing src/utils.py")


REPO_ROOT = find_repo_root(Path(__file__).resolve().parent)
sys.path.insert(0, str(REPO_ROOT))

from src.utils import reconstruct_from_sequence  # noqa: E402


def safe_json_loads(line: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(line)
    except Exception:
        return None


def mapped_smiles_from_plain(smiles: str) -> str:
    """Assign atom-map numbers 1..N to an RDKit Mol built from the given SMILES, then re-emit mapped SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid input SMILES: {smiles}")
    for i, atom in enumerate(mol.GetAtoms()):
        atom.SetAtomMapNum(i + 1)
    # Keep isomeric to match inference side as much as possible
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def _clear_aromaticity_inplace(rw: Chem.RWMol) -> None:
    """Clear aromatic flags and convert aromatic bond type to SINGLE (best-effort)."""
    for at in rw.GetAtoms():
        if at.GetIsAromatic():
            at.SetIsAromatic(False)
    for b in rw.GetBonds():
        if b.GetIsAromatic():
            b.SetIsAromatic(False)
        if b.GetBondType() == Chem.rdchem.BondType.AROMATIC:
            b.SetBondType(Chem.rdchem.BondType.SINGLE)


def canonical_smiles_from_mol_best_effort(mol: Chem.Mol) -> str:
    """
    Convert an RDKit Mol to a RDKit-parseable canonical SMILES.
    Strategy:
      1) Try full sanitize + canonical smiles.
      2) Fallback: clear aromaticity, sanitize without KEKULIZE, export kekule SMILES, re-parse and canonicalize.
    """
    m = Chem.Mol(mol)

    # Remove atom-map numbers (output should be plain SMILES)
    for at in m.GetAtoms():
        at.SetAtomMapNum(0)

    # Remove explicit Hs to reduce SMILES weirdness
    try:
        m = Chem.RemoveHs(m)
    except Exception:
        pass

    # Path A: normal sanitize
    try:
        m.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    try:
        Chem.SanitizeMol(m)
        return Chem.MolToSmiles(m, isomericSmiles=True)
    except Exception:
        pass

    # Path B: best-effort dearomatize + kekule output
    rw = Chem.RWMol(m)
    _clear_aromaticity_inplace(rw)
    m2 = rw.GetMol()
    try:
        m2.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    try:
        # Skip KEKULIZE to avoid kekulization crashes on broken aromaticity
        Chem.SanitizeMol(m2, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
    except Exception:
        # continue anyway
        pass

    s = Chem.MolToSmiles(m2, isomericSmiles=True, kekuleSmiles=True)
    mm = Chem.MolFromSmiles(s)
    if mm is None:
        raise ValueError("Unable to produce RDKit-parseable SMILES from applied edits")
    return Chem.MolToSmiles(mm, isomericSmiles=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input JSONL from inference (e.g., MYSET_deepseek.jsonl)")
    ap.add_argument("--output", required=True, help="Output JSONL with edited SMILES added")
    ap.add_argument("--smiles-out", default=None, help="Optional .smi output (edited_smiles per line)")
    ap.add_argument("--keep-failed", action="store_true", help="Keep records even if apply failed (with apply_error)")
    ap.add_argument("--dedup", action="store_true", help="Deduplicate by edited SMILES (canonical)")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    smi_fh = open(args.smiles_out, "w", encoding="utf-8") if args.smiles_out else None

    total = llm_ok = apply_ok = 0
    seen = set()

    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for ln, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue

            rec = safe_json_loads(line)
            if rec is None:
                bad = {"status": False, "error": f"JSON decode failed at line {ln}", "raw_line": line[:500]}
                if args.keep_failed:
                    fout.write(json.dumps(bad, ensure_ascii=False) + "\n")
                continue

            total += 1
            if rec.get("status") is True:
                llm_ok += 1

            smiles = rec.get("smiles")
            edits = rec.get("edits")
            rec_out = dict(rec)

            try:
                if not smiles or not isinstance(edits, list) or len(edits) == 0:
                    raise ValueError("Missing smiles/edits in record")

                smi_mapped = mapped_smiles_from_plain(smiles)
                res = reconstruct_from_sequence(smi_mapped, edits, sanitize=True, assign_stereo=True)

                edited_smiles = canonical_smiles_from_mol_best_effort(res["mol"])

                if args.dedup:
                    if edited_smiles in seen:
                        continue
                    seen.add(edited_smiles)

                rec_out["apply_status"] = True
                rec_out["smiles_mapped_input"] = smi_mapped
                rec_out["edited_smiles"] = edited_smiles

                apply_ok += 1
                fout.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                if smi_fh:
                    smi_fh.write(edited_smiles + "\n")

            except Exception as e:
                rec_out["apply_status"] = False
                rec_out["apply_error"] = repr(e)
                if args.keep_failed:
                    fout.write(json.dumps(rec_out, ensure_ascii=False) + "\n")

    if smi_fh:
        smi_fh.close()

    print(f"[DONE] read={total} llm_status_ok={llm_ok} apply_ok={apply_ok} output={out_path}")
    if args.smiles_out:
        print(f"[DONE] wrote smiles to {args.smiles_out}")
    if args.dedup:
        print(f"[DONE] dedup unique={len(seen)}")


if __name__ == "__main__":
    main()
