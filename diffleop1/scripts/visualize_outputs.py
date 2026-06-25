#!/usr/bin/env python3
"""Generate 2D structure and protein-ligand binding images from sampling outputs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from rdkit import Chem
from rdkit.Chem import AllChem, Draw

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIST = ROOT / "outputs" / "good_molecules.txt"
DEFAULT_OUT = ROOT / "outputs" / "visualizations"

ATOM_COLORS = {
    "C": "#404040",
    "N": "#3050F8",
    "O": "#FF0D0D",
    "S": "#FFFF30",
    "F": "#90E050",
    "Cl": "#1FF01F",
    "Br": "#A62929",
    "P": "#FF8000",
    "H": "#FFFFFF",
}


def parse_good_molecules(list_path: Path) -> list[dict]:
    entries = []
    for line in list_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("=") or line.startswith("Good") or line.startswith("Criteria"):
            continue
        if line.startswith("SAScore"):
            continue
        parts = re.split(r"\s{2,}", line)
        if len(parts) < 3:
            continue
        sa, sc, sdf_path = parts[0], parts[1], parts[2]
        sdf = Path(sdf_path)
        if not sdf.is_absolute():
            sdf = ROOT / sdf
        if not sdf.exists():
            continue
        entries.append({"sa": sa, "sc": sc, "sdf": sdf})
    return entries


def slug_from_sdf(sdf: Path) -> str:
    parts = sdf.parts
    try:
        idx = parts.index("outputs")
        return "__".join(parts[idx + 1 :]).replace(".sdf", "")
    except ValueError:
        return sdf.stem


def read_metadata(sdf_dir: Path) -> tuple[str | None, Path | None]:
    meta = sdf_dir / "smiles_retain.smi"
    if not meta.exists():
        return None, None
    lines = [ln.strip() for ln in meta.read_text().splitlines() if ln.strip()]
    pdb = None
    smiles = lines[0] if lines else None
    for ln in lines:
        if ln.endswith(".pdb"):
            pdb = Path(ln)
            if not pdb.is_absolute():
                pdb = ROOT / pdb
            break
    return smiles, pdb


def load_mol(sdf: Path) -> Chem.Mol | None:
    mol = Chem.SDMolSupplier(str(sdf), removeHs=False)[0]
    if mol is None:
        return None
    if mol.GetNumConformers() == 0:
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, AllChem.ETKDG())
    return mol


def draw_2d(mol: Chem.Mol, out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Draw.MolToFile(mol, str(out_path), size=(900, 700), legend=title)


def parse_pdb_atoms(pdb_path: Path) -> list[tuple[str, np.ndarray]]:
    atoms = []
    for line in pdb_path.read_text().splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        if len(line) < 54:
            continue
        name = line[12:16].strip()
        if name.startswith("H"):
            continue
        element = line[76:78].strip() or name[0]
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        atoms.append((element, np.array([x, y, z], dtype=float)))
    return atoms


def ligand_coords_and_bonds(mol: Chem.Mol):
    conf = mol.GetConformer()
    coords = []
    elements = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        p = conf.GetAtomPosition(atom.GetIdx())
        coords.append([p.x, p.y, p.z])
        elements.append(atom.GetSymbol())
    idx_map = {}
    heavy_idx = 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        idx_map[atom.GetIdx()] = heavy_idx
        heavy_idx += 1
    bonds = []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a not in idx_map or b not in idx_map:
            continue
        bonds.append((idx_map[a], idx_map[b]))
    return np.array(coords, dtype=float), elements, bonds


def draw_binding(mol: Chem.Mol, pdb_path: Path, out_path: Path, title: str, cutoff: float = 10.0) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lig_coords, lig_elems, lig_bonds = ligand_coords_and_bonds(mol)
    center = lig_coords.mean(axis=0)
    protein_atoms = parse_pdb_atoms(pdb_path)

    nearby = []
    for elem, pos in protein_atoms:
        if np.linalg.norm(pos - center) <= cutoff:
            nearby.append((elem, pos))

    fig = plt.figure(figsize=(10, 8), dpi=150)
    ax = fig.add_subplot(111, projection="3d")

    if nearby:
        p_coords = np.stack([p for _, p in nearby])
        ax.scatter(
            p_coords[:, 0],
            p_coords[:, 1],
            p_coords[:, 2],
            c="#7FB3D5",
            s=18,
            alpha=0.55,
            depthshade=True,
            label=f"Protein pocket ({len(nearby)} atoms)",
        )

    for i, j in lig_bonds:
        xs = [lig_coords[i, 0], lig_coords[j, 0]]
        ys = [lig_coords[i, 1], lig_coords[j, 1]]
        zs = [lig_coords[i, 2], lig_coords[j, 2]]
        ax.plot(xs, ys, zs, c="#222222", linewidth=2.0, alpha=0.95)

    colors = [ATOM_COLORS.get(e, "#FF69B4") for e in lig_elems]
    ax.scatter(
        lig_coords[:, 0],
        lig_coords[:, 1],
        lig_coords[:, 2],
        c=colors,
        s=120,
        edgecolors="black",
        linewidths=0.4,
        depthshade=True,
        label="Generated ligand",
    )

    all_pts = [lig_coords]
    if nearby:
        all_pts.append(p_coords)
    pts = np.vstack(all_pts)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    mid = (mins + maxs) / 2
    span = max((maxs - mins).max() / 2, 3.0)
    ax.set_xlim(mid[0] - span, mid[0] + span)
    ax.set_ylim(mid[1] - span, mid[1] + span)
    ax.set_zlim(mid[2] - span, mid[2] + span)
    ax.set_xlabel("X (Å)")
    ax.set_ylabel("Y (Å)")
    ax.set_zlabel("Z (Å)")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.view_init(elev=20, azim=45)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_index_html(out_dir: Path, items: list[dict]) -> None:
    rows = []
    for item in items:
        slug = item["slug"]
        rows.append(
            f"""
            <section>
              <h2>{slug}</h2>
              <p>SAScore: {item['sa']} | SCScore: {item['sc']}</p>
              <p>Protein: {item.get('protein', 'N/A')}</p>
              <div class="grid">
                <figure>
                  <img src="2d/{slug}.png" alt="2D structure"/>
                  <figcaption>2D structure</figcaption>
                </figure>
                <figure>
                  <img src="binding/{slug}.png" alt="Binding view"/>
                  <figcaption>Protein-ligand binding (10 Å pocket)</figcaption>
                </figure>
              </div>
            </section>
            """
        )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Diffleop1 Visualizations</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #fafafa; }}
    h1 {{ margin-bottom: 8px; }}
    section {{ background: white; border-radius: 8px; padding: 16px; margin: 20px 0; box-shadow: 0 1px 4px rgba(0,0,0,.08); }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 4px; }}
    figcaption {{ text-align: center; color: #555; margin-top: 6px; }}
  </style>
</head>
<body>
  <h1>Generated Molecule Visualizations</h1>
  <p>Source: good_molecules.txt ({len(items)} molecules)</p>
  {''.join(rows)}
</body>
</html>
"""
    (out_dir / "index.html").write_text(html)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", type=Path, default=DEFAULT_LIST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cutoff", type=float, default=10.0)
    args = parser.parse_args()

    entries = parse_good_molecules(args.list)
    if not entries:
        raise SystemExit(f"No molecules found in {args.list}")

    out_2d = args.out / "2d"
    out_binding = args.out / "binding"
    gallery_items = []

    for entry in entries:
        sdf: Path = entry["sdf"]
        slug = slug_from_sdf(sdf)
        mol = load_mol(sdf)
        if mol is None:
            print(f"[skip] failed to read {sdf}")
            continue

        smiles, pdb = read_metadata(sdf.parent)
        title = f"{slug}\nSA={entry['sa']} SC={entry['sc']}"

        draw_2d(mol, out_2d / f"{slug}.png", title)
        print(f"[2d] {slug}")

        if pdb and pdb.exists():
            draw_binding(mol, pdb, out_binding / f"{slug}.png", title, cutoff=args.cutoff)
            print(f"[binding] {slug} <- {pdb.name}")
            protein_name = str(pdb)
        else:
            print(f"[binding-skip] no pdb for {slug}")
            protein_name = "N/A"

        gallery_items.append(
            {
                "slug": slug,
                "sa": entry["sa"],
                "sc": entry["sc"],
                "protein": protein_name,
            }
        )

    write_index_html(args.out, gallery_items)
    print(f"\nDone. Gallery: {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
