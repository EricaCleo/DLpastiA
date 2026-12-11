"""Report figure: 2a timing study heatmap, LPIPS change against RePaint (0.0717) for every schedule x strength (one-sided holes,
48 faces, K=3, same noise in every run). Numbers are the timing-study results (outputs/results_timing, see
scripts/make_timing_figures.py); this script only redraws them at report column width with short row labels.
    python scripts/make_heatmap_figure.py            # -> report/figures/timing_heatmap.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

p = argparse.ArgumentParser(); p.add_argument("--out", default="report/figures/timing_heatmap.png")
a = p.parse_args()

LAMS = ["0.02", "0.05", "0.1", "0.3", "1"]
# row label: (LPIPS per lambda, change vs RePaint in %, significance stars)
ROWS = [
    ("every step", [.083, .107, .121, .124, .123], [16.5, 50.0, 68.9, 73.2, 72.3], ["***"] * 5),
    ("first 50%", [.072, .072, .073, .076, .079], [0.2, 0.9, 2.1, 6.4, 10.3], ["", "", "*", "**", "***"]),
    ("last 50%", [.083, .107, .121, .124, .123], [15.9, 49.5, 68.8, 73.2, 72.3], ["***"] * 5),
    ("last 20%", [.082, .105, .120, .124, .123], [13.9, 46.6, 67.5, 73.2, 72.3], ["***"] * 5),
    (r"$t_\mathrm{edit}$", [.072, .073, .076, .083, .090], [0.4, 2.0, 6.3, 16.3, 25.4], ["", "", "**", "***", "***"]),
    ("Asyrp", [.087, .091, .092, .094, .095], [21.0, 26.7, 28.8, 31.1, 33.2], ["***"] * 5),
]
INK, INK2, SURF = "#1a1a1a", "#4a4a4a", "#ffffff"
# all changes are >= 0 (no cell beats RePaint), so one hue, light -> dark (sequential), not a diverging map
cmap = LinearSegmentedColormap.from_list("seq", ["#f7f7f7", "#f6c6c0", "#e8837a", "#c8423b"])
V = 75

plt.rcParams.update({"font.size": 8, "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
fig, ax = plt.subplots(figsize=(3.3, 2.1))
d = np.array([r[2] for r in ROWS])
ax.imshow(d, cmap=cmap, vmin=0, vmax=V, aspect="auto")
for i, (_, lp, ch, st) in enumerate(ROWS):
    for j in range(len(LAMS)):
        dark = ch[j] > 0.8 * V                                  # white text only on the darkest cells (contrast)
        ax.text(j, i, f"+{ch[j]:.1f}%{st[j]}", ha="center", va="center", fontsize=7, color=SURF if dark else INK)
ax.set_xticks(range(len(LAMS))); ax.set_xticklabels([rf"${l}$" for l in LAMS])
ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([r[0] for r in ROWS])
ax.set_xlabel(r"nudge strength $\lambda$", color=INK2)
ax.xaxis.set_label_position("top"); ax.xaxis.tick_top()
ax.tick_params(length=0, colors=INK2, labelsize=8)
for s_ in ax.spines.values():
    s_.set_visible(False)
ax.set_xticks(np.arange(-.5, len(LAMS)), minor=True); ax.set_yticks(np.arange(-.5, len(ROWS)), minor=True)
ax.grid(which="minor", color=SURF, linewidth=1.5)                                 # thin surface gap between cells
ax.tick_params(which="minor", length=0)
fig.tight_layout(pad=0.2)
fig.savefig(a.out, dpi=400, facecolor=SURF)
print("saved", a.out)
