"""Report figure: how much each 2a nudge schedule actually reaches the sample (total nudge weight) vs. the LPIPS harm.
Total nudge weight = sum over the nudged reverse steps (incl. RePaint resampling) of the weight with which the change
of the predicted clean image enters the update: c1_t (normal DDPM update) or sqrt(abar_{t-1}) (Asyrp's update).
LPIPS changes are the timing-study results (one-sided holes, 48 faces, K=3, lambda=0.02, same noise for every run)."""
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.diffusion import Diffusion, repaint_schedule

p = argparse.ArgumentParser(); p.add_argument("--out", default="report/figures/dose.pdf")
p.add_argument("--t-edit-frac", type=float, default=0.68); p.add_argument("--resamples", type=int, default=5)
a = p.parse_args()
d = Diffusion(T=1000, steps=250, device="cpu"); n = d.num_steps
sch = repaint_schedule(n, 10, a.resamples)
steps = [t for t, u in zip(sch[:-1], sch[1:]) if u < t]
F = a.t_edit_frac
S = [  # name, nudged?, asymmetric, LPIPS change vs RePaint in % (+ = worse), significant
    ("first 50%", lambda t: t >= 0.5 * n, False, 0.2, False),
    ("until t_edit", lambda t: t >= (1 - F) * n, False, 0.4, False),
    ("last 20%", lambda t: t < 0.2 * n, False, 13.9, True),
    ("last 50%", lambda t: t < 0.5 * n, False, 15.9, True),
    ("every step", lambda t: True, False, 16.5, True),
    ("Asyrp (t_edit)", lambda t: t >= (1 - F) * n, True, 21.0, True),
]
rows = []
for name, on, asy, harm, sig in S:
    w = sum(float(d.alphas_cumprod_prev[t].sqrt() if asy else d.post_c1[t]) for t in steps if on(t))
    rows.append((name, w, harm, sig)); print(f"{name:16s} total weight {w:7.2f}  LPIPS +{harm}%")
fig, ax = plt.subplots(figsize=(3.3, 2.2))
for name, w, harm, sig in rows:
    ax.scatter(w, harm, s=28, color="#2b6cb0" if sig else "#a0aec0", zorder=3)
    off = {"first 50%": (-4, 6), "until t_edit": (5, 6), "last 50%": (-38, 6), "every step": (6, -7),
           "last 20%": (6, -7), "Asyrp (t_edit)": (-30, -12)}[name]
    ax.annotate(name, (w, harm), textcoords="offset points", xytext=off, fontsize=7)
ax.set_xscale("log"); ax.set_xlim(1.5, 400); ax.set_ylim(-2, 24)
ax.set_xlabel(r"total nudge weight $\sum_t k_t$ (log)", fontsize=8); ax.set_ylabel("LPIPS vs. RePaint (%)", fontsize=8)
ax.axhline(0, color="#718096", lw=0.8); ax.tick_params(labelsize=7); ax.grid(alpha=0.3, lw=0.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(a.out); print("saved", a.out)
