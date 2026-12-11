"""Evaluate a sanity baseline (grey fill, mirror paste) on the fixed test set. The real methods have their own scripts
(m3_stylegan_noninversion.py, m4_mirror_conditioned.py, m5_repaint.py, m6_mirror_guided_repaint.py).
    python scripts/run_eval.py --method mirror_paste --n 100 --mask square
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.eval import evaluate, save_result
from src.methods import GreyFill, MirrorPaste

BASELINES = {"grey_fill": GreyFill, "mirror_paste": MirrorPaste}

ap = argparse.ArgumentParser()
ap.add_argument("--method", required=True, choices=list(BASELINES))
ap.add_argument("--mask", default="square", choices=["square", "one_sided", "centre"])
ap.add_argument("--n", type=int, default=None)
ap.add_argument("--no-lpips", action="store_true")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--image-size", type=int, default=None, help="evaluation resolution (default: as data.yaml)")
ap.add_argument("--save-dir", default=None, help="save composited fills as PNGs")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
method = BASELINES[a.method]()
from src.data import load_config
cfg = load_config()
if a.image_size:
    cfg["image_size"] = a.image_size
res = evaluate(method, a.mask, a.n, batch_size=a.batch, device=dev, use_lpips=not a.no_lpips, save_dir=a.save_dir, cfg=cfg)
res["image_size"] = cfg["image_size"]
print(a.method, a.mask, {k: v for k, v in res.items() if k not in ("per_image", "indices")})
save_result(method.name, a.mask, res)
