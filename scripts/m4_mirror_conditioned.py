"""Methods 1a/1b/1c: StyleGAN with the mirrored input (supervised). Checkpoint / result names keep the old numbering:
    1a = mirror_04a (mirror input only), 1b = mirror_04b (+ strict symmetry loss), 1c = mirror_04c_tol (+ tolerant loss).
    python scripts/m4_mirror_conditioned.py train --ckpt checkpoints/mirror_04a_128.pt                                  # 1a
    python scripts/m4_mirror_conditioned.py train --symmetry 0.1 --ckpt checkpoints/mirror_04b_128.pt                   # 1b
    python scripts/m4_mirror_conditioned.py train --symmetry 0.1 --symmetry-mode tolerant --ckpt checkpoints/mirror_04c_tol_128.pt  # 1c
    python scripts/m4_mirror_conditioned.py eval  --ckpt checkpoints/mirror_04a_128.pt --name mirror_04a --mask one_sided
"""
import argparse

from _common import add_eval_args, add_gan_train_args, gan_train, run_eval

ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
t = sub.add_parser("train"); add_gan_train_args(t, "checkpoints/mirror_04a_128.pt")
t.add_argument("--symmetry", type=float, default=0.0, help="symmetry-loss weight (0 = 1a, 0.1 = 1b / 1c)")
t.add_argument("--symmetry-mode", default="strict", choices=["strict", "tolerant"],
               help="strict = 1b (pixel by pixel); tolerant = 1c (outlines, 16x16, small shift, weighted by the real face)")
e = sub.add_parser("eval"); add_eval_args(e)
e.add_argument("--ckpt", default="checkpoints/mirror_04a_128.pt")
e.add_argument("--name", default="mirror_conditioned", help="result name, e.g. mirror_04a / mirror_04b")
e.add_argument("--ablate", default="none", choices=["none", "blank", "shuffled"],
               help="test-time ablation of the mirror channels: blank = no mirror, shuffled = another face's mirror")
a = ap.parse_args()

if a.cmd == "train":
    gan_train("mirror", a, sym_w=a.symmetry, sym_mode=a.symmetry_mode)
else:
    from _common import device
    from src.methods.mirror_conditioned import MirrorConditionedInpainter
    m = MirrorConditionedInpainter.from_ckpt(a.ckpt, device())
    m.name, m.ablate = a.name, a.ablate
    run_eval(m, a)
