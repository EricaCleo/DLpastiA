"""Quick CPU smoke test of all methods (1, 1a, 1b, 1c, 2, 2a) with tiny models, before using the cluster GPU. A few minutes.
    python scripts/smoke_test.py            # LPIPS off (no weight download needed)
    python scripts/smoke_test.py --lpips    # also test LPIPS (needs the AlexNet/LPIPS weights, cached after first use)
Needs the dataset (data/raw/afhq) for the evaluation parts. Writes nothing into outputs/.
"""
import argparse
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch.utils.data import DataLoader, TensorDataset

ap = argparse.ArgumentParser()
ap.add_argument("--lpips", action="store_true")
a = ap.parse_args()
S, TMP = 64, Path(tempfile.mkdtemp())
results = []


def check(name):
    def deco(fn):
        try:
            fn()
            results.append((name, "PASS", ""))
        except Exception as e:
            traceback.print_exc()
            results.append((name, "FAIL", f"{type(e).__name__}: {str(e)[:90]}"))
        return fn
    return deco


def evaluate_tiny(method, mask="one_sided"):
    from src.data import load_config
    from src.eval import evaluate
    cfg = load_config(); cfg["image_size"] = S
    r = evaluate(method, mask, n_images=4, batch_size=2, K=2, device="cpu", use_lpips=a.lpips, cfg=cfg)
    assert all(v == v for v in r.values()), f"NaN in {r}"
    return r


def rand_loader(n=16, bs=8):
    return DataLoader(TensorDataset(torch.rand(n, 3, S, S) * 2 - 1), batch_size=bs, drop_last=True)


@check("data: dataset, fixed test masks")
def _():
    from src.data import get_datasets
    tr, te = get_datasets()
    x, m, xm = te[0]
    assert len(tr) > 1000 and len(te) > 100 and torch.equal(m, te[0][1])


@check("baselines (grey fill, mirror paste)")
def _():
    from src.methods import GreyFill, MirrorPaste
    for M in (GreyFill, MirrorPaste):
        evaluate_tiny(M())


@check("methods 2 / 2a: train tiny U-ViT DDPM + RePaint + mirror nudge (late, early, Asyrp) evaluate")
def _():
    from src.diffusion import EpsUViT, load_eps_model
    from src.diffusion.train import train_ddpm
    from src.methods.mirror_diffusion import MirrorGuidedRePaint
    from src.methods.repaint import RePaint
    train_ddpm(EpsUViT(image_size=S, patch=8, dim=32, depth=3, heads=4), rand_loader(), TMP / "uvit.pt", max_steps=4, save_every=4, device="cpu", log_every=100)
    net = load_eps_model(TMP / "uvit.pt")
    assert type(net).__name__ == "EpsUViT"
    evaluate_tiny(RePaint(net, steps=5, jump_length=2, resamples=2, device="cpu"))
    for when, asym in (("late", False), ("early", False), ("early", True)):
        evaluate_tiny(MirrorGuidedRePaint(net, lam=0.1, guide_frac=0.5, guide_when=when, asymmetric=asym,
                                          steps=5, jump_length=2, resamples=2, device="cpu"))


def gan_cfg(mode):
    return dict(mode=mode, size=S, z_dim=32, w_dim=32, base=1024, cap=32, map_layers=2)


def gan_loader():
    from src.data import get_datasets
    tr, _ = get_datasets()
    tr.size = S
    return DataLoader(tr, batch_size=8, shuffle=True, drop_last=True)


@check("methods 1 / 1a / 1b / 1c GAN train + resume")
def _():
    from src.gan import train_gan
    for mode, sym, name in [("comod", 0.0, "comod"), ("mirror", 0.0, "m04a"), ("mirror", 0.1, "m04b"), ("mirror", 0.1, "m04c_tol")]:
        ck = TMP / f"{name}.pt"
        train_gan(gan_cfg(mode), gan_loader(), ck, device="cpu", lpips_w=1.0 if a.lpips else 0.0, sym_w=sym,
                  sym_mode="tolerant" if name.endswith("tol") else "strict", max_steps=3, save_every=3, sample_every=100, log_every=100, r1_every=2)
        train_gan(gan_cfg(mode), gan_loader(), ck, device="cpu", lpips_w=1.0 if a.lpips else 0.0, sym_w=sym,
                  sym_mode="tolerant" if name.endswith("tol") else "strict", max_steps=5, save_every=5, sample_every=100, log_every=100, r1_every=2)           # resumes at step 3
        assert torch.load(ck)["step"] == 5


@check("methods 1 / 1a / 1b / 1c evaluate (+ mirror ablation)")
def _():
    from src.methods.mirror_conditioned import MirrorConditionedInpainter
    from src.methods.stylegan_noninversion import CoModGANInpainter
    evaluate_tiny(CoModGANInpainter.from_ckpt(TMP / "comod.pt", "cpu"))
    for n in ("m04a", "m04b", "m04c_tol"):
        evaluate_tiny(MirrorConditionedInpainter.from_ckpt(TMP / f"{n}.pt", "cpu"), "one_sided")
    m = MirrorConditionedInpainter.from_ckpt(TMP / "m04a.pt", "cpu")
    for ab in ("blank", "shuffled"):
        m.ablate = ab
        evaluate_tiny(m, "one_sided")


@check("per-method scripts: command-line interfaces parse")
def _():
    for f in ["m3_stylegan_noninversion", "m4_mirror_conditioned", "m5_repaint", "m6_mirror_guided_repaint"]:
        for sub in ([], ["train"], ["eval"]) if f != "m6_mirror_guided_repaint" else ([], ["eval"]):
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / f"{f}.py"), *sub, "--help"], capture_output=True, text=True)
            assert r.returncode == 0, f"{f} {' '.join(sub)}: {r.stderr[-200:]}"


print("\n" + "=" * 78)
for name, status, msg in results:
    print(f"{status:5} {name}" + (f"   <- {msg}" if msg else ""))
failed = [r for r in results if r[1] == "FAIL"]
print("=" * 78 + f"\n{len(results) - len(failed)}/{len(results)} passed")
sys.exit(1 if failed else 0)
