"""Build / load the noise predictor (U-ViT) from a checkpoint saved by src/diffusion/train.py."""
import torch

from .uvit import EpsUViT


def build_eps_model(cfg):
    """cfg saved in a checkpoint -> model."""
    cfg = dict(cfg)
    arch = cfg.pop("arch", None)
    assert arch == "uvit", f"checkpoint backbone is '{arch}', only the U-ViT is supported"
    return EpsUViT(**cfg)


def load_eps_model(ckpt_path, device="cpu", use_ema=True):
    ck = torch.load(ckpt_path, map_location=device)
    m = build_eps_model(ck["cfg"]).to(device)
    m.load_state_dict(ck["ema"] if use_ema and "ema" in ck else ck["model"])
    return m.eval()
