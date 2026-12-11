"""Method 2a (ours): RePaint with a mirror nudge. Training-free: it reuses the diffusion model of method 2.

At a guided step, with P_t the model's predicted clean face (predicted x0):
    M = flip(x_known)                              # the REAL visible pixels, mirrored (not the model's guess)
    u = hole * flip(visible)                       # only hole pixels whose mirror partner is visible
    s = symmetry_score(x_known, visible)           # 0 = asymmetric ... 1 = symmetric (per face)
    P_t <- P_t + lam * s * u * (M - P_t)
Which steps are guided: guide_when / guide_frac (e.g. the last 20%, the first 50%, or until Asyrp's t_edit).
How the change enters the update: normal (weight c1, see RePaint._reverse_step) or asymmetric (Asyrp, weight sqrt(abar_{t-1})).
"""
import torch

from .repaint import RePaint


def mirrored(t):
    """Left-right flip about the image centre."""
    return torch.flip(t, [3])


def symmetry_score(x, visible):
    """Per-face score in [0,1]: 1 - (mean |x - flip(x)| over pixel pairs that are both visible) / 2."""
    pair = visible * mirrored(visible)
    diff = ((x - mirrored(x)).abs() * pair).sum((1, 2, 3)) / (3 * pair.sum((1, 2, 3))).clamp_min(1)
    return (1 - diff / 2).clamp(0, 1)  # |diff| <= 2 for values in [-1,1]


def mirror_guidance(x0_hat, x_known, hole, lam=0.1, adaptive=True):
    """Move the predicted clean face a fraction lam * s of the way towards the mirror, only where the mirror is visible."""
    visible = 1 - hole
    use = hole * mirrored(visible)
    s = symmetry_score(x_known, visible)[:, None, None, None] if adaptive else 1.0
    return x0_hat + lam * s * use * (mirrored(x_known) - x0_hat)


class MirrorGuidedRePaint(RePaint):
    name = "mirror_guided_repaint"

    def __init__(self, model, lam=0.1, adaptive=True, guide_frac=1.0, guide_when="late", asymmetric=False, **kw):
        """guide_when='late': nudge only in the LAST guide_frac of the steps (low noise, detail);
        guide_when='early': only in the FIRST guide_frac (high noise, rough layout), then plain RePaint steps.
        asymmetric: Asyrp-style update (change only the predicted x0, keep the original direction; see RePaint)."""
        super().__init__(model, **kw)
        assert guide_when in ("late", "early")
        self.lam, self.adaptive, self.guide_frac = lam, adaptive, guide_frac
        self.guide_when, self.asymmetric = guide_when, asymmetric

    def guide(self, x0_hat, gt, keep, t=None):
        if t is not None:
            n = self.diff.num_steps                         # t counts DOWN: n-1 = pure noise ... 0 = almost clean
            if self.guide_when == "late" and t >= self.guide_frac * n:
                return x0_hat
            if self.guide_when == "early" and t < (1 - self.guide_frac) * n:
                return x0_hat
        return mirror_guidance(x0_hat, gt, 1 - keep, self.lam, self.adaptive)
