# What's Behind the Square? Does Facial Symmetry Help Image Inpainting?

Deep Learning course project (Group 2). We fill a square hole in 128x128 animal faces (AFHQ) and test whether the
left-right symmetry of faces helps, in a supervised GAN inpainter and in a diffusion inpainter. The report is in `report/`.

## Methods
| # | Method | Code | Checkpoint / result name |
|---|--------|------|--------------------------|
| 1 | StyleGAN inpainting baseline (CoModGAN-style) | `src/methods/stylegan_noninversion.py`, `scripts/m3_stylegan_noninversion.py` | `comod_128.pt` / `stylegan_noninversion` |
| 1a | 1 + mirrored input (8 channels) | `src/methods/mirror_conditioned.py`, `scripts/m4_mirror_conditioned.py` | `mirror_04a_128.pt` / `mirror_04a` |
| 1b | 1a + strict symmetry loss | same, `--symmetry 0.1` | `mirror_04b_128.pt` / `mirror_04b` |
| 1c | 1a + tolerant symmetry loss | same, `--symmetry 0.1 --symmetry-mode tolerant` | `mirror_04c_tol_128.pt` / `mirror_04c_tol` |
| 2 | RePaint with a U-ViT diffusion model | `src/methods/repaint.py`, `scripts/m5_repaint.py` | `uvit_128.pt` / `repaint_uvit` |
| 2a | 2 + mirror nudge on the predicted x0 (training-free) | `src/methods/mirror_diffusion.py`, `scripts/m6_mirror_guided_repaint.py` | `uvit_128.pt` / `mirror_guided_repaint_uvit`, timing study `m6t_*` |

The script and checkpoint names keep the numbering of an earlier plan (m3 to m6, 04a to 04c). The table above maps them
to the numbering used in the report.

## Layout
```
configs/data.yaml              dataset, hole and split settings (shared by all methods)
src/data/                      dataset, [-1,1] normalisation, fixed test holes (random / one-sided / centre)
src/eval/                      metrics (LPIPS, PSNR, SSIM, FID, diversity), evaluation loop, saved results
src/gan/                       StyleGAN2-style encoder/generator/discriminator, generator inputs, symmetry losses, training
src/diffusion/                 DDPM schedule, U-ViT noise predictor, training, RePaint jump schedule
src/methods/                   one Inpainter per method (fill(masked, mask, K)), plus grey-fill / mirror-paste baselines
scripts/m3_..m6_*.py           train / eval command per method (see the table)
scripts/run_eval.py            sanity baselines (grey fill, mirror paste)
scripts/smoke_test.py          tiny CPU test of every method: run it before using the cluster GPU
scripts/diffusion_timeline.py  Asyrp t_edit of our diffusion model (when the predicted x0 is decided)
scripts/diffusion_trajectory.py, make_timing_figures.py, make_dose_figure.py   method 2a timing study and its figures
scripts/make_figures.py, make_grid.py, mirror_examples.py, analyse_mirror_gain.py, compare_paired.py, show_results.py
                               result tables, paired tests and figures
slurm/                         cluster job script, pipeline stages (run_pipeline.sh), environment setup, code sync
report/                        CVPR-style final report (LaTeX, figures, single-file Overleaf version)
```

## Reproducing
```bash
pip install -r requirements.txt
export KAGGLE_API_TOKEN=...     # never commit this
python scripts/download_data.py
python scripts/prepare_data.py
python scripts/smoke_test.py
```
On the cluster every step is a stage of `slurm/run_pipeline.sh`, submitted with `sbatch slurm/run_job.sbatch "bash slurm/run_pipeline.sh <stage>"`:

| Stage | What it does |
|-------|--------------|
| `train_comod`, `train_mirror_04a`, `train_mirror_04b`, `train_mirror_04c_tol` | train 1, 1a, 1b, 1c for the same number of steps |
| `train_uvit` | train the U-ViT diffusion model used by 2 and 2a |
| `eval_gan`, `eval_uvit` | 48 test faces per hole type, with saved fills for the pictures |
| `final_eval` | final numbers: GANs and baselines on all 1,500 test faces, 2 and 2a on 300 faces |
| `ablate_mirror` | does 1a use the mirror? (mirror channels blanked or taken from another face) |
| `timing_study` | 2a: six nudge schedules x five strengths on one-sided holes, same noise in every run |

Test holes are fixed by seed, so every method is scored on identical faces and holes.
