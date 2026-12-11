"""
Draw Figure 5 of the dissertation: structure of the three-model ablation.

The wording follows the final dissertation. The figure in the PDF was drawn with the
same content and a slightly different layout.

Writes: results/figures/figure_05_ablation_design.png
"""
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PROJECT = str(Path(__file__).resolve().parents[2])
FIG_DIR = f"{PROJECT}/results/figures"
os.makedirs(FIG_DIR, exist_ok=True)

BLUE, ORANGE, GREY, INK = '#2c6fbb', '#d97706', '#9ca3af', '#222222'
BOX_FILL, FIXED_TINT, FREE_TINT = '#f5f5f5', '#edf3fa', '#fdf4e8'

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['DejaVu Sans', 'Arial'],
                     'savefig.dpi': 300})

fig, ax = plt.subplots(figsize=(11.0, 9.2))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
fig.canvas.draw()
_inv = ax.transData.inverted()


def box(cx, cy, w, h, fill, edge, lw=1.2):
    ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                 boxstyle="round,pad=0.4,rounding_size=1.2",
                 linewidth=lw, edgecolor=edge, facecolor=fill, zorder=2))


def txt(x, y, s, fs, max_w, **kw):
    """Place text, then shrink it until its width fits inside max_w units."""
    t = ax.text(x, y, s, ha='center', va='center', fontsize=fs, **kw)
    r = fig.canvas.get_renderer()
    for _ in range(80):
        bb = t.get_window_extent(renderer=r)
        w = _inv.transform((bb.x1, 0))[0] - _inv.transform((bb.x0, 0))[0]
        if w <= max_w or t.get_fontsize() <= 6.5:
            break
        t.set_fontsize(t.get_fontsize() - 0.25)
    return t


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                 mutation_scale=16, linewidth=1.3, color='#555555', zorder=1))


def elbow(x1, y1, ym, x2, y2):
    ax.plot([x1, x1, x2], [y1, ym, ym], color='#555555', lw=1.3, zorder=1)
    ax.add_patch(FancyArrowPatch((x2, ym), (x2, y2), arrowstyle='-|>',
                 mutation_scale=16, linewidth=1.3, color='#555555', zorder=1))


# ================= main spine =================
box(50, 94, 68, 7.5, BOX_FILL, '#666666')
txt(50, 95.6, "Six industrial tasks  T1\u2013T6", 12.5, 63,
    fontweight='bold', color=INK)
txt(50, 92.4, "point-to-point transfers with industrial motivation; "
              "T6 reserved as the detailed case study", 9.5, 63, color='#444444')
arrow(50, 90.0, 50, 86.6)

box(50, 81, 68, 9.5, BOX_FILL, '#666666')
txt(50, 84.0, "Calibrated grey-box digital twin", 12.5, 63,
    fontweight='bold', color=INK)
txt(50, 81.0, r"$E_{\mathrm{total}} \;=\; E_{\mathrm{mech}} \,+\, "
              r"\Delta_{\mathrm{NN}} \,+\, P_{\mathrm{idle}}\, t$",
    12, 63, color=INK)
txt(50, 78.2, "calibrated RNEA   \u00b7   frozen residual network   \u00b7   "
              "measured idle power", 9.5, 63, color='#444444')
arrow(50, 75.9, 50, 72.5)

box(50, 68, 68, 7.5, BOX_FILL, '#666666')
txt(50, 69.6, "1,000 candidate trajectories per pool", 12.5, 63,
    fontweight='bold', color=INK)
txt(50, 66.4, "sampled within the five-constraint safety envelope", 9.5, 63,
    color='#444444')

elbow(50, 63.9, 60.5, 26.5, 56.9)
elbow(50, 63.9, 60.5, 73.5, 56.9)

# ================= pool panels =================
def chip(cx, cy, label, edge):
    box(cx, cy, 34, 4.6, 'white', edge, lw=1.5)
    txt(cx, cy, label, 9.8, 30.5, color=INK)


box(26.5, 43.5, 43, 26, FIXED_TINT, BLUE, lw=1.6)
txt(26.5, 53.4, "Fixed-time pool", 12.5, 38, fontweight='bold', color=BLUE)
txt(26.5, 50.6, "common duration per task  \u2192  idle term cancels",
    9.5, 38, color='#444444')
chip(26.5, 45.8, r"White-box:  $E_{\mathrm{mech}} + E_{\mathrm{idle}}$", BLUE)
chip(26.5, 39.6, r"Full grey-box:  $E_{\mathrm{mech}} + \Delta_{\mathrm{NN}}"
                 r" + E_{\mathrm{idle}}$", ORANGE)
txt(26.5, 34.4, "time-only baseline undefined (duration constant)",
    9, 38, style='italic', color='#666666')

box(73.5, 43.5, 43, 26, FREE_TINT, ORANGE, lw=1.6)
txt(73.5, 53.4, "Free-time pool", 12.5, 38, fontweight='bold', color=ORANGE)
txt(73.5, 50.6, "duration varies with the candidate", 9.5, 38, color='#444444')
chip(73.5, 46.2, r"Time-only:  $P_{\mathrm{idle}}\, t$", GREY)
chip(73.5, 40.2, r"White-box:  $E_{\mathrm{mech}} + E_{\mathrm{idle}}$", BLUE)
chip(73.5, 34.2, r"Full grey-box:  $E_{\mathrm{mech}} + \Delta_{\mathrm{NN}}"
                 r" + E_{\mathrm{idle}}$", ORANGE)

elbow(26.5, 30.1, 26.7, 50, 23.4)
elbow(73.5, 30.1, 26.7, 50, 23.4)

# ================= selection & execution =================
box(50, 19.8, 74, 7.0, BOX_FILL, '#666666')
txt(50, 21.3, "Each model selects its best and its worst candidate",
    12, 69, fontweight='bold', color=INK)
txt(50, 18.3, "detailed task T6: five best and five worst per model",
    9.5, 69, color='#444444')
arrow(50, 15.9, 50, 12.5)

box(50, 8.0, 84, 8.0, BOX_FILL, '#666666')
txt(50, 9.8, "Deduplicated union: 60 distinct trajectories; "
             "41 recordings retained (24 fixed, 17 free)",
    11.5, 78, fontweight='bold', color=INK)
txt(50, 6.4, "all predictions committed to a manifest before any motion",
    9.5, 78, color='#444444')

out = f"{FIG_DIR}/figure_05_ablation_design.png"
fig.savefig(out, bbox_inches='tight', facecolor='white')
plt.close(fig)
print("saved: results/figures/figure_05_ablation_design.png")
