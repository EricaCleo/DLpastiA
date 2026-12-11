"""Method 2: RePaint with a U-ViT noise predictor. `train` trains the unconditional DDPM (also used by method 2a).
    python scripts/m5_repaint.py train --amp --ckpt checkpoints/uvit_128.pt
    python scripts/m5_repaint.py eval  --ckpt checkpoints/uvit_128.pt --name repaint_uvit --mask one_sided --n 48 --K 3 --resamples 5
"""
import argparse

from _common import add_eval_args, device, run_eval

ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
t = sub.add_parser("train")
t.add_argument("--image-size", type=int, default=128)
t.add_argument("--batch-size", type=int, default=16)
t.add_argument("--max-steps", type=int, default=300_000)
t.add_argument("--lr", type=float, default=1e-4)
t.add_argument("--save-every", type=int, default=1000)
t.add_argument("--workers", type=int, default=4)
t.add_argument("--amp", action="store_true")
t.add_argument("--patch", type=int, default=4, help="U-ViT patch size")
t.add_argument("--dim", type=int, default=512, help="U-ViT width")
t.add_argument("--depth", type=int, default=13, help="U-ViT blocks (odd)")
t.add_argument("--heads", type=int, default=8, help="U-ViT attention heads")
t.add_argument("--ckpt", default="checkpoints/uvit_128.pt")
e = sub.add_parser("eval"); add_eval_args(e)
e.add_argument("--ckpt", default="checkpoints/uvit_128.pt")
e.add_argument("--steps", type=int, default=250)
e.add_argument("--jump-length", type=int, default=10)
e.add_argument("--resamples", type=int, default=5)
e.add_argument("--name", default=None, help="result name, e.g. repaint_uvit (default: repaint)")
a = ap.parse_args()

if a.cmd == "train":
    from torch.utils.data import DataLoader
    from src.data import get_datasets, load_config
    from src.diffusion import EpsUViT
    from src.diffusion.train import train_ddpm
    cfg = load_config(); cfg["image_size"] = a.image_size
    train_ds, _ = get_datasets(cfg)
    loader = DataLoader(train_ds, a.batch_size, shuffle=True, num_workers=a.workers, drop_last=True, pin_memory=True)
    model = EpsUViT(image_size=a.image_size, patch=a.patch, dim=a.dim, depth=a.depth, heads=a.heads)
    print("device", device(), "| arch uvit | train images", len(train_ds), "| params (M):", round(sum(p.numel() for p in model.parameters()) / 1e6, 1), flush=True)
    train_ddpm(model, loader, a.ckpt, a.max_steps, a.lr, save_every=a.save_every, device=device(), amp=a.amp)
else:
    from src.diffusion import load_eps_model
    from src.methods.repaint import RePaint
    m = RePaint(load_eps_model(a.ckpt, device()), steps=a.steps, jump_length=a.jump_length, resamples=a.resamples, device=device())
    if a.name:
        m.name = a.name
    run_eval(m, a)
