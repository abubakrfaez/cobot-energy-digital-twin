"""
Draw Figures 6 to 12 of the dissertation.

  figure_06_prediction_mae.png         mean absolute error of each model
  figure_07_white_vs_full.png          full grey-box error against white-box error
  figure_08_energy_decomposition.png   idle and mechanical energy, best and worst
  figure_09_energy_range_per_task.png  best-to-worst range per task
  figure_10_energy_vs_duration.png     free pool, energy against duration
  figure_11_joint_shares.png           mechanical work per joint, free pool
  figure_12_t6_detailed.png            detailed task T6, measured against predicted

Reads : data/ablation_session/*_ABL_*.csv.xz
        results/tables/per_trajectory.csv (run 01 and 02 first)
Writes: results/figures/
"""
import os, glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.integrate import trapezoid
from scipy.stats import spearmanr, pearsonr

# ===================================================================
# CONFIG
# ===================================================================
PROJECT = str(Path(__file__).resolve().parents[2])
LAB = f"{PROJECT}/data/ablation_session"
ABL_DIR = f"{PROJECT}/results/tables"
OUT = f"{PROJECT}/results/figures"
os.makedirs(OUT, exist_ok=True)

P_IDLE = 32.6
VEL = [f"vel{i}" for i in range(1, 8)]
TAU = [f"tau{i}" for i in range(1, 8)]

# task renaming: raw id -> chapter id + descriptive label
TASK_MAP = {
    "T01": ("T1", "Conveyor"),
    "T02": ("T2", "Palletising"),
    "T04": ("T3", "Obstacle"),
    "T05": ("T4", "Welding"),
    "T09": ("T5", "Base rot."),
    "T11": ("T6", "Deep transfer"),
}
TASK_ORDER = ["T01", "T02", "T04", "T05", "T09", "T11"]   # raw order
def newid(raw):  return TASK_MAP.get(raw, (raw, raw))[0]
def newlabel(raw): return TASK_MAP.get(raw, (raw, raw))[1]

# ---- palette ----
BLUE   = "#2c6fbb"
ORANGE = "#d97706"
GREY   = "#9ca3af"
GREEN  = "#2e8b57"
RED    = "#c0392b"
INK    = "#222222"

# ---- common figure style ----
plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#444444",
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "figure.autolayout": False,
})
try:  # prefer a clean sans-serif if present
    for pref in ["DejaVu Sans", "Arial", "Helvetica"]:
        if any(pref in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = pref
            break
except Exception:
    pass

def despine_grid(ax):
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

def headroom(ax, vals, base=0.0, factor=1.15):
    """Set y-limit to leave headroom above the tallest value."""
    vals = [v for v in np.atleast_1d(vals) if v == v]  # drop NaN
    if not vals:
        return
    ax.set_ylim(base, max(vals) * factor)

# ===================================================================
# DATA LOADING (same rules as 01_measure_session.py)
# ===================================================================
def parse(fn):
    b = os.path.basename(fn).replace(".csv.xz", "").replace("_ABL_fixed", "").replace("_ABL_free", "")
    p = b.split("_"); task = p[0]; pool = p[1]
    kind = ("best" if ("best" in b and "worst" not in b)
            else ("worst" if ("worst" in b and "best" not in b) else "mixed"))
    models = [m for m in ["greedy", "white", "full"] if m in b]
    return b, task, pool, models, kind

def measure_full(path):
    """Total/idle/mech decomposition AND per-joint work, one file, one
    motion window (|vel|>0.02), the same window as in 01_measure_session.py."""
    df = pd.read_csv(path)
    t = df["t"].values
    P = df["base_voltage"].values * df["base_current"].values
    mv = np.abs(df[VEL].values).max(axis=1) > 0.02
    out = {"E_meas": np.nan, "dur": np.nan, "E_idle": np.nan,
           "E_mech_meas": np.nan, "jwork": None}
    if mv.sum() < 5:
        out["E_meas"] = float(trapezoid(P, t)); out["dur"] = float(t[-1] - t[0])
        return out
    i0 = int(np.argmax(mv)); i1 = int(len(mv) - np.argmax(mv[::-1]))
    ts = t[i0:i1]
    E_meas = float(trapezoid(P[i0:i1], ts)); dur = float(t[i1 - 1] - t[i0])
    idle = ~mv
    P_idle_meas = float(np.median(P[idle])) if idle.sum() > 5 else P_IDLE
    E_idle = P_idle_meas * dur
    E_mech_meas = max(E_meas - E_idle, 0.0)
    jw = {}
    for j in range(1, 8):
        tau = df[f"tau{j}"].values[i0:i1]; vel = df[f"vel{j}"].values[i0:i1]
        jw[j] = float(trapezoid(np.abs(tau * vel), ts))
    out.update(E_meas=E_meas, dur=dur, E_idle=E_idle,
               E_mech_meas=E_mech_meas, jwork=jw)
    return out

def load_all():
    """Return two DataFrames: d (per trajectory) and j (per joint tidy)."""
    rows, jrows = [], []
    for f in sorted(glob.glob(f"{LAB}/*_ABL_*.csv.xz")):
        stem, task, pool, models, kind = parse(f)
        m = measure_full(f)
        pf = pw = pg = np.nan   # filled by merge_saved_predictions()
        rows.append(dict(stem=stem, task=task, pool=pool, models=";".join(models),
                         kind=kind, E_meas=m["E_meas"], dur=m["dur"],
                         E_idle=m["E_idle"], E_mech_meas=m["E_mech_meas"],
                         pred_full=pf, pred_white=pw, pred_greedy=pg))
        if m["jwork"] is not None:
            tot = sum(m["jwork"].values())
            for jj in range(1, 8):
                jrows.append(dict(stem=stem, task=task, pool=pool, kind=kind,
                                  joint=jj, work_J=m["jwork"][jj],
                                  share_pct=100 * m["jwork"][jj] / tot if tot > 0 else 0))
    return pd.DataFrame(rows), pd.DataFrame(jrows)

# Predictions come from the final table, where every T6 recording carries the
# prediction of the candidate it really contains (02_identify_t6_recordings.py).
def merge_saved_predictions(d):
    p = f"{ABL_DIR}/per_trajectory.csv"
    if not os.path.exists(p):
        return d
    saved = pd.read_csv(p)[["stem", "pred_full", "pred_white", "pred_greedy"]]
    saved = saved.set_index("stem")
    for col in ["pred_full", "pred_white", "pred_greedy"]:
        mask = d[col].isna()
        d.loc[mask, col] = d.loc[mask, "stem"].map(saved[col])
    return d

# ===================================================================
# FIGURE 6: prediction MAE per model, two pools
# ===================================================================
def fig_prediction_mae(d):
    def mae(model, pool):
        col = f"pred_{model}"
        s = d[(d.pool == pool) & d["models"].str.contains(model)]
        s = s[s[col].notna() & (s[col] > 0)]
        if not len(s): return np.nan
        return 100 * ((s["E_meas"] - s[col]).abs() / s["E_meas"]).mean()

    fixed_models = ["white", "full"]
    free_models = ["greedy", "white", "full"]
    fixed_vals = [mae(m, "fixed") for m in fixed_models]
    free_vals = [mae(m, "free") for m in free_models]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4))
    # fixed
    cols1 = [BLUE, ORANGE]
    b1 = a1.bar(range(len(fixed_models)), fixed_vals, color=cols1,
                edgecolor=INK, linewidth=0.6, width=0.6)
    a1.set_xticks(range(len(fixed_models)))
    a1.set_xticklabels(["White-box", "Full grey-box"])
    a1.set_ylabel("Mean absolute error (%)")
    a1.set_title("(a) Fixed-time pool")
    headroom(a1, fixed_vals)
    for r, v in zip(b1, fixed_vals):
        a1.text(r.get_x() + r.get_width() / 2, v, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    despine_grid(a1)
    # free
    cols2 = [GREY, BLUE, ORANGE]
    b2 = a2.bar(range(len(free_models)), free_vals, color=cols2,
                edgecolor=INK, linewidth=0.6, width=0.6)
    a2.set_xticks(range(len(free_models)))
    a2.set_xticklabels(["Time-only", "White-box", "Full grey-box"])
    a2.set_ylabel("Mean absolute error (%)")
    a2.set_title("(b) Free-time pool")
    headroom(a2, free_vals)
    for r, v in zip(b2, free_vals):
        a2.text(r.get_x() + r.get_width() / 2, v, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    despine_grid(a2)

    fig.tight_layout()
    fig.savefig(f"{OUT}/figure_06_prediction_mae.png", bbox_inches="tight")
    plt.close(fig)
    print("  figure_06_prediction_mae.png")

# ===================================================================
# FIGURE 7: white vs full residual scatter
# ===================================================================
def fig_white_vs_full(d):
    both = d[d["models"].str.contains("white") & d["models"].str.contains("full")].copy()
    both = both[both["pred_white"].notna() & both["pred_full"].notna()]
    both["err_white"] = (both["E_meas"] - both["pred_white"]).abs()
    both["err_full"] = (both["E_meas"] - both["pred_full"]).abs()

    fig, ax = plt.subplots(figsize=(6.2, 6))
    lim = max(both["err_white"].max(), both["err_full"].max()) * 1.12
    ax.plot([0, lim], [0, lim], "--", color="#888", lw=1.2, label="Equal error (y = x)")
    for pool, col, mk, lab in [("fixed", BLUE, "o", "Fixed-time"),
                                ("free", ORANGE, "s", "Free-time")]:
        s = both[both.pool == pool]
        ax.scatter(s["err_white"], s["err_full"], c=col, marker=mk, s=70,
                   edgecolor=INK, linewidth=0.6, zorder=3, label=lab)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("White-box absolute error (J)")
    ax.set_ylabel("Full grey-box absolute error (J)")
    ax.set_title("Neural residual: help or harm?")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax.text(0.97, 0.04, "points above the line: residual made it worse",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9, style="italic", color=RED)
    ax.grid(alpha=0.25); ax.set_axisbelow(True)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(f"{OUT}/figure_07_white_vs_full.png", bbox_inches="tight")
    plt.close(fig)
    print("  figure_07_white_vs_full.png")

# ===================================================================
# FIGURE 8: energy decomposition (idle + mech), two pools
# ===================================================================
def fig_decomposition(d):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    for ax, pool in zip(axes, ["fixed", "free"]):
        # per task: best & worst measured idle + mech
        labels, idle_b, mech_b, idle_w, mech_w = [], [], [], [], []
        for raw in TASK_ORDER:
            s = d[(d.pool == pool) & (d.task == raw)]
            b = s[s.kind == "best"]; w = s[s.kind == "worst"]
            if not len(b) or not len(w):
                continue
            labels.append(newid(raw))
            idle_b.append(b["E_idle"].mean()); mech_b.append(b["E_mech_meas"].mean())
            idle_w.append(w["E_idle"].mean()); mech_w.append(w["E_mech_meas"].mean())
        x = np.arange(len(labels)); wd = 0.38
        # best bars (left), worst bars (right)
        ax.bar(x - wd/2, idle_b, wd, color=GREY, edgecolor=INK, linewidth=0.5,
               label="Idle")
        ax.bar(x - wd/2, mech_b, wd, bottom=idle_b, color=BLUE, edgecolor=INK,
               linewidth=0.5, label="Mechanical")
        ax.bar(x + wd/2, idle_w, wd, color=GREY, edgecolor=INK, linewidth=0.5,
               hatch="//")
        ax.bar(x + wd/2, mech_w, wd, bottom=idle_w, color=BLUE, edgecolor=INK,
               linewidth=0.5, hatch="//")
        tops = [i+m for i, m in zip(idle_b, mech_b)] + [i+m for i, m in zip(idle_w, mech_w)]
        headroom(ax, tops)
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylabel("Measured energy (J)")
        ax.set_title(f"({'a' if pool=='fixed' else 'b'}) {pool.capitalize()}-time pool"
                     "  —  solid: best, hatched: worst")
        despine_grid(ax)
        if pool == "fixed":
            ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(f"{OUT}/figure_08_energy_decomposition.png", bbox_inches="tight")
    plt.close(fig)
    print("  figure_08_energy_decomposition.png")

# ===================================================================
# FIGURE 9: best-to-worst range per task, two pools
# ===================================================================
def fig_savings(d):
    labels, sav_fixed, sav_free = [], [], []
    for raw in TASK_ORDER:
        labels.append(newid(raw))
        for pool, store in [("fixed", sav_fixed), ("free", sav_free)]:
            s = d[(d.pool == pool) & (d.task == raw)]
            b = s[s.kind == "best"]["E_meas"]; w = s[s.kind == "worst"]["E_meas"]
            store.append(100 * (w.mean() - b.mean()) / w.mean()
                         if len(b) and len(w) else np.nan)

    x = np.arange(len(labels)); wd = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.8))
    b1 = ax.bar(x - wd/2, sav_fixed, wd, color=BLUE, edgecolor=INK,
                linewidth=0.6, label="Fixed-time (geometry only)")
    b2 = ax.bar(x + wd/2, sav_free, wd, color=ORANGE, edgecolor=INK,
                linewidth=0.6, label="Free-time (geometry + duration)")
    for bars, vals in [(b1, sav_fixed), (b2, sav_free)]:
        for r, v in zip(bars, vals):
            if v == v:
                ax.text(r.get_x() + r.get_width()/2, v, f"{v:.0f}%",
                        ha="center", va="bottom", fontsize=8.5)
    headroom(ax, [v for v in sav_fixed + sav_free if v == v])
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Measured best-to-worst energy range (%)")
    ax.set_title("Best-to-worst energy range by task and timing regime")
    ax.legend(loc="upper center", frameon=True)
    despine_grid(ax)
    fig.tight_layout()
    fig.savefig(f"{OUT}/figure_09_energy_range_per_task.png", bbox_inches="tight")
    plt.close(fig)
    print("  figure_09_energy_range_per_task.png")

# ===================================================================
# FIGURE 10: free-pool energy vs duration
# ===================================================================
def fig_energy_time(d):
    fr = d[d.pool == "free"].copy()
    fr = fr[fr["E_meas"].notna() & fr["dur"].notna()]
    r_p = pearsonr(fr["dur"], fr["E_meas"])[0]
    r_s = spearmanr(fr["dur"], fr["E_meas"]).correlation

    fig, ax = plt.subplots(figsize=(7, 5.2))
    for kind, col, mk, lab in [("best", GREEN, "o", "Best"),
                                ("worst", RED, "s", "Worst"),
                                ("mixed", GREY, "^", "Mixed")]:
        s = fr[fr.kind == kind]
        if len(s):
            ax.scatter(s["dur"], s["E_meas"], c=col, marker=mk, s=65,
                       edgecolor=INK, linewidth=0.5, zorder=3, label=lab)
    # regression line
    coef = np.polyfit(fr["dur"], fr["E_meas"], 1)
    xs = np.linspace(fr["dur"].min(), fr["dur"].max(), 100)
    ax.plot(xs, np.polyval(coef, xs), "--", color="#555", lw=1.3,
            label="Linear fit", zorder=2)
    ax.set_xlabel("Measured duration (s)")
    ax.set_ylabel("Measured total energy (J)")
    ax.set_title("Free-time pool: energy is governed by duration")
    ax.text(0.04, 0.96, f"Pearson r = {r_p:.3f}\nSpearman \u03c1 = {r_s:.3f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#ccc"))
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(f"{OUT}/figure_10_energy_vs_duration.png", bbox_inches="tight")
    plt.close(fig)
    print("  figure_10_energy_vs_duration.png")

# ===================================================================
# FIGURE 11: joint shares, free pool, Best vs Worst
# ===================================================================
def fig_joint_shares(j):
    fr = j[(j.pool == "free") & (j.kind.isin(["best", "worst"]))]
    jnames = ["J1\nbase", "J2\nshoulder", "J3\narm", "J4\nelbow",
              "J5\nforearm", "J6\nwrist1", "J7\nwrist2"]
    best = [fr[(fr.kind == "best") & (fr.joint == jj)]["share_pct"].mean()
            for jj in range(1, 8)]
    worst = [fr[(fr.kind == "worst") & (fr.joint == jj)]["share_pct"].mean()
             for jj in range(1, 8)]
    nb = fr[fr.kind == "best"]["stem"].nunique()
    nw = fr[fr.kind == "worst"]["stem"].nunique()

    x = np.arange(7); wd = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.8))
    b1 = ax.bar(x - wd/2, best, wd, color=GREEN, edgecolor=INK, linewidth=0.6,
                label=f"Best (n={nb})")
    b2 = ax.bar(x + wd/2, worst, wd, color=RED, edgecolor=INK, linewidth=0.6,
                label=f"Worst (n={nw})")
    for bars, vals in [(b1, best), (b2, worst)]:
        for r, v in zip(bars, vals):
            if v >= 5:  # only label the meaningful ones
                ax.text(r.get_x() + r.get_width()/2, v, f"{v:.0f}",
                        ha="center", va="bottom", fontsize=8)
    headroom(ax, best + worst)
    ax.set_xticks(x); ax.set_xticklabels(jnames)
    ax.set_ylabel("Share of measured mechanical work (%)")
    ax.set_title("Free-time pool: inefficient postures shift load "
                 "from shoulder to elbow")
    ax.legend(loc="upper right", frameon=True)
    despine_grid(ax)
    fig.tight_layout()
    fig.savefig(f"{OUT}/figure_11_joint_shares.png", bbox_inches="tight")
    plt.close(fig)
    print("  figure_11_joint_shares.png")

# ===================================================================
# FIGURE 12: detailed task (T6) ranking fidelity
# Each model is scored on the trajectories it selected, with its own
# prediction. Spearman rho is computed per model.
# ===================================================================
def fig_t6_detailed(d):
    t6 = d[d.task == "T11"].copy()

    # model -> (colour, marker, prediction column)
    STYLE = {
        "greedy": (GREY,   "^", "pred_greedy"),
        "white":  (BLUE,   "o", "pred_white"),
        "full":   (ORANGE, "s", "pred_full"),
    }
    POOL_MODELS = {"fixed": ["white", "full"],
                   "free":  ["greedy", "white", "full"]}
    LABEL = {"greedy": "Time-only", "white": "White-box", "full": "Full grey-box"}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, pool in zip(axes, ["fixed", "free"]):
        s = t6[t6.pool == pool]
        all_x, all_y = [], []
        rho_lines = []
        for model in POOL_MODELS[pool]:
            col, mk, pcol = STYLE[model]
            # trajectories this model selected (its name appears in models),
            # scored with this model's own prediction
            sm = s[s["models"].str.contains(model)].copy()
            sm = sm[sm[pcol].notna() & sm["E_meas"].notna()]
            if not len(sm):
                continue
            ax.scatter(sm[pcol], sm["E_meas"], c=col, marker=mk, s=80,
                       edgecolor=INK, linewidth=0.6, zorder=3,
                       label=LABEL[model])
            all_x += list(sm[pcol]); all_y += list(sm["E_meas"])
            if len(sm) >= 3:
                rho = spearmanr(sm[pcol], sm["E_meas"]).correlation
                rho_lines.append(f"{LABEL[model]}: \u03c1 = {rho:.2f} (n={len(sm)})")
            else:
                rho_lines.append(f"{LABEL[model]}: n={len(sm)}")

        if all_x:
            lim = max(max(all_x), max(all_y)) * 1.10
            lo = min(min(all_x), min(all_y)) * 0.90
            ax.plot([lo, lim], [lo, lim], "--", color="#888", lw=1.1,
                    label="y = x", zorder=2)
            xs = np.linspace(lo, lim, 50)
            ax.fill_between(xs, xs * 0.8, xs * 1.2, color=GREEN, alpha=0.08,
                            zorder=1)
            ax.set_xlim(lo, lim); ax.set_ylim(lo, lim)
            ax.text(0.04, 0.96, "\n".join(rho_lines),
                    transform=ax.transAxes, ha="left", va="top", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#ccc"))
        ax.set_xlabel("Predicted energy, each model's own (J)")
        ax.set_ylabel("Measured energy (J)")
        ax.set_title(f"({'a' if pool=='fixed' else 'b'}) {pool.capitalize()}-time pool")
        ax.legend(loc="lower right", frameon=True, fontsize=8)
        ax.grid(alpha=0.25); ax.set_axisbelow(True)
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle("Detailed task T6: ranking fidelity, each model on its own selections",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(f"{OUT}/figure_12_t6_detailed.png", bbox_inches="tight")
    plt.close(fig)
    print("  figure_12_t6_detailed.png")

# ===================================================================
# MAIN
# ===================================================================
def main():
    print("=" * 60)
    print("FIGURES 6 TO 12")
    print("=" * 60)

    if not glob.glob(f"{LAB}/*_ABL_*.csv.xz"):
        print("!! No recordings found in data/ablation_session.")
        return

    d, j = load_all()
    d = merge_saved_predictions(d)
    print(f"loaded {len(d)} trajectories, {d['stem'].nunique()} unique | "
          f"{len(j)} joint rows")
    print()
    print("writing figures:")
    fig_prediction_mae(d)
    fig_white_vs_full(d)
    fig_decomposition(d)
    fig_savings(d)
    fig_energy_time(d)
    fig_joint_shares(j)
    fig_t6_detailed(d)
    print()
    print("=" * 60)
    print("7 figures saved in results/figures")
    print("=" * 60)


if __name__ == "__main__":
    main()
