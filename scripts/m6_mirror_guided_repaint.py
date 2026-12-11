"""Method 2a (ours): RePaint with a mirror nudge on the predicted x0. NO training of its own: it reuses the model of method 2.
    # final setting (last 20% of the steps, lambda = 0.02):
    python scripts/m6_mirror_guided_repaint.py eval --ckpt checkpoints/uvit_128.pt --lam 0.02 --guide-frac 0.2 --name mirror_guided_repaint_uvit --mask one_sided
    # timing study: first 50% of the steps / until Asyrp's t_edit with the asymmetric update (see slurm/run_pipeline.sh timing_study)
    python scripts/m6_mirror_guided_repaint.py eval --lam 0.3 --guide-when early --guide-frac 0.5 --seed 0 --mask one_sided
    python scripts/m6_mirror_guided_repaint.py eval --lam 0.3 --guide-when early --guide-frac 0.68 --asymmetric --seed 0 --mask one_sided
"""
import argparse

from _common import add_eval_args, device, run_eval

ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
sub.add_parser("train", help="(no training: train the diffusion model with m5_repaint.py train)")
e = sub.add_parser("eval"); add_eval_args(e)
e.add_argument("--ckpt", default="checkpoints/uvit_128.pt")
e.add_argument("--steps", type=int, default=250)
e.add_argument("--jump-length", type=int, default=10)
e.add_argument("--resamples", type=int, default=5)
e.add_argument("--lam", type=float, default=0.02, help="nudge strength: fraction of the way towards the mirror (0 = plain RePaint)")
e.add_argument("--guide-frac", type=float, default=0.2, help="fraction of the steps with the nudge (1.0 = all steps)")
e.add_argument("--guide-when", default="late", choices=["late", "early"],
               help="late = the LAST guide-frac of the steps (detail); early = the FIRST guide-frac (rough layout), then plain RePaint")
e.add_argument("--asymmetric", action="store_true",
               help="Asyrp-style update: change only the predicted x0, keep the original direction (much stronger early)")
e.add_argument("--fixed", action="store_true", help="do not scale the nudge by the face's symmetry score s")
e.add_argument("--name", default="mirror_guided_repaint", help="result name")
e.add_argument("--seed", type=int, default=None, help="fix the random noise, so different nudge settings are compared on identical noise")
a = ap.parse_args()

if a.cmd == "train":
    raise SystemExit("Method 2a needs no training: it reuses the model from `python scripts/m5_repaint.py train`.")
from src.diffusion import load_eps_model
from src.methods.mirror_diffusion import MirrorGuidedRePaint
if a.seed is not None:
    import torch
    torch.manual_seed(a.seed)
m = MirrorGuidedRePaint(load_eps_model(a.ckpt, device()), lam=a.lam, adaptive=not a.fixed, guide_frac=a.guide_frac,
                        guide_when=a.guide_when, asymmetric=a.asymmetric, steps=a.steps, jump_length=a.jump_length,
                        resamples=a.resamples, device=device())
m.name = a.name
run_eval(m, a)
