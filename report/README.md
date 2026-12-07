# Final report (CVPR author kit, 8 pages max excluding references)

Matches the final presentation deck (methods 1, 1a, 1b, 1c; 2, 2a; 2a in the main table = our first nudge setting,
last 20% of the steps, lambda = 0.02, as in the deck's "LPIPS across models" chart).

Build: `pdflatex main && bibtex main && pdflatex main && pdflatex main` (or upload this folder to Overleaf).

## Figures
- `hole_types.png` - the three hole types (Fig. 1)
- `gan_examples.png` - StyleGAN fills, rows taken from the deck's example grids
- `timing_heatmap.png`, `tradeoff.png` - timing-study charts, exported from the deck
- `timing_wild.png` - 2a schedules on wild animals
- `dose.pdf` - made by `python scripts/make_dose_figure.py`

## Optional
If the 2a run with the nudge in the first 50% of the steps is ever done on all 300 faces
(`LAM=0.02 FRAC=0.5 bash slurm/run_pipeline.sh final_early`, results name `mirror_guided_repaint_early_uvit`),
it can be added as an extra row of Table 2.
