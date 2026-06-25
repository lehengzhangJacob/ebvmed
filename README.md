# EBV Med — Structure-Based Drug Design Pipeline

Integrated workflow for AI-assisted lead optimization:

- **diffleop1** — Diffleop + DiffInt (hydrogen-bond guidance) fusion experiments
- **SynCraft-Core / SynCraft-Core_path10** — LLM-based synthesizability optimization
- **TankBind-main** — Binding affinity prediction
- **DiffInt-main** — Hydrogen-bond guided diffusion (reference)
- **diffleop / Diffleop-main** — Diffleop paper baselines

## Key outputs

- Generated molecules: `diffleop1/outputs/`
- Filtered hits: `diffleop1/outputs/good_molecules.txt`
- Visualizations: `diffleop1/outputs/visualizations/` (open `index.html`)

## Visualization

```bash
cd diffleop1
conda run -n tankbind_py38 python scripts/visualize_outputs.py
```

## Notes

Large datasets, checkpoints, and proxy configs are excluded via `.gitignore`.
Download CrossDocked pocket10 and Diffleop checkpoints separately per project READMEs.
