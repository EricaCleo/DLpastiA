# Final report (CVPR author kit, 8 pages max excluding references)

Build: `pdflatex main && bibtex main && pdflatex main && pdflatex main` (or upload this folder to Overleaf).

## Still to fill in (shown in red in the PDF)
1. **2a row of Table 2** (`sec/5_results.tex`, the `\pend` cells): the 2a run with the nudge in the
   first 50% of the steps, lambda = 0.02, 300 faces, all three hole types:

       sbatch --time=06:00:00 slurm/run_job.sbatch "LAM=0.02 FRAC=0.5 bash slurm/run_pipeline.sh final_early"

   then `python scripts/show_results.py` (results name `mirror_guided_repaint_early_uvit`) and replace each `\pend`.
2. **Figure 2** (`figures/gan_examples.png`), on the cluster:

       python scripts/make_grid.py --mask one_sided --methods stylegan_noninversion mirror_04a mirror_04b mirror_04c_tol \
           --n 48 --pick 3 20 36 41 44 --out report/figures/gan_examples.png

   (rows 0-16 cats, 17-32 dogs, 33-47 wild; change `--pick` to taste) and copy the PNG into `report/figures/`.

## Figures
- `hole_types.png` - the three hole types (Fig. 1)
- `timing_wild.png` - 2a timing schedules on wild animals (Fig. 3)
- `dose.pdf` - made by `python scripts/make_dose_figure.py` (Fig. 4)
