"""
Share of the measured mechanical work carried by each joint.

Dissertation: Section 4.6.1 and Figure 11.
For each of the 41 recordings |torque * velocity| is integrated per joint over the
same motion window as in 01_measure_session.py. The shares are then averaged over the
best and the worst selections of each pool.

Reads : data/ablation_session/*_ABL_*.csv.xz
Writes: results/tables/joint_shares_per_trajectory.csv
        results/tables/joint_shares_aggregated.csv
"""
import os, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.integrate import trapezoid

# ===================================================================
# CONFIG
# ===================================================================
PROJECT = str(Path(__file__).resolve().parents[2])
LAB = f"{PROJECT}/data/ablation_session"
OUT = f"{PROJECT}/results/tables"
os.makedirs(OUT, exist_ok=True)

VEL = [f'vel{i}' for i in range(1, 8)]
TAU = [f'tau{i}' for i in range(1, 8)]
JOINT_NAMES = {1: "J1 base", 2: "J2 shoulder", 3: "J3 arm",
               4: "J4 elbow", 5: "J5 forearm", 6: "J6 wrist1",
               7: "J7 wrist2"}
MOVE_THR = 0.02

report = []
def say(s=""):
    print(s); report.append(s)

# ---------- file name -> task, pool, models, best or worst ----------
def parse(fn):
    b = os.path.basename(fn).replace('.csv.xz', '').replace('_ABL_fixed', '').replace('_ABL_free', '')
    p = b.split('_'); task = p[0]; pool = p[1]
    kind = ('best' if ('best' in b and 'worst' not in b)
            else ('worst' if ('worst' in b and 'best' not in b) else 'mixed'))
    models = [m for m in ['greedy', 'white', 'full'] if m in b]
    return b, task, pool, models, kind

# ---------- per-joint work over the motion window ----------
def joint_work(path):
    """Integrate |tau_j*vel_j| dt per joint over the SAME motion window
    (|vel|>0.02) used for E_meas. Returns (work_dict, n_move) or (None, 0)."""
    df = pd.read_csv(path)
    need = ['t'] + VEL + TAU
    miss = [c for c in need if c not in df.columns]
    if miss:
        say(f"    !! {os.path.basename(path)} missing {miss[:5]}"
            f"{'...' if len(miss) > 5 else ''}")
        return None, 0
    t = df['t'].values
    mv = np.abs(df[VEL].values).max(axis=1) > MOVE_THR
    if mv.sum() < 5:
        say(f"    !! {os.path.basename(path)}: <5 moving samples, skipped")
        return None, 0
    i0 = int(np.argmax(mv)); i1 = int(len(mv) - np.argmax(mv[::-1]))
    ts = t[i0:i1]
    work = {}
    for j in range(1, 8):
        tau = df[f'tau{j}'].values[i0:i1]
        vel = df[f'vel{j}'].values[i0:i1]
        work[j] = float(trapezoid(np.abs(tau * vel), ts))
    return work, int(mv.sum())

# ===================================================================
# main
# ===================================================================
def main():
    say("=" * 70)
    say("JOINT SHARES OF THE MECHANICAL WORK, hardware session")
    say("=" * 70)
    files = sorted(glob.glob(f"{LAB}/*_ABL_*.csv.xz"))
    say(f"recordings found : {len(files)}")
    if not files:
        say("!! No files found. Edit LAB at the top of this script.")
        say(f"   Looked in: {os.path.abspath(LAB)}")
        return
    say("")

    rows = []
    ok, bad = 0, 0
    for f in files:
        stem, task, pool, models, kind = parse(f)
        work, nmove = joint_work(f)
        if work is None:
            bad += 1; continue
        ok += 1
        total = sum(work.values())
        for j in range(1, 8):
            rows.append(dict(
                stem=stem, task=task, pool=pool,
                models=';'.join(models), kind=kind, joint=j,
                joint_name=JOINT_NAMES[j], work_J=work[j],
                share_pct=100.0 * work[j] / total if total > 0 else 0.0))

    say("")
    say(f"files analysed : {ok} | skipped {bad}")
    if ok == 0:
        say("!! Nothing analysed, check the column names in the raw files.")
        return

    tidy = pd.DataFrame(rows)
    tidy.to_csv(f"{OUT}/joint_shares_per_trajectory.csv", index=False)

    # keep only clean best/worst for the contrast (drop 'mixed')
    bw = tidy[tidy['kind'].isin(['best', 'worst'])].copy()

    # ---------------- per-joint share tables ----------------
    say("")
    say("=" * 70)
    say("PER-JOINT SHARE OF MEASURED MECHANICAL WORK (%)")
    say("mean across trajectories, Best vs Worst, by pool")
    say("=" * 70)

    def share_of(sub, j):
        jj = sub[sub['joint'] == j]
        return jj['share_pct'].mean() if len(jj) else float('nan')

    agg = []
    for pool in ['fixed', 'free']:
        for kind in ['best', 'worst']:
            sub = bw[(bw.pool == pool) & (bw.kind == kind)]
            if sub.empty:
                continue
            n = sub['stem'].nunique()
            say(f"\n--- {pool.upper()} pool, {kind.upper()}  (n={n}) ---")
            for j in range(1, 8):
                v = share_of(sub, j)
                bar = "#" * int(round(v / 2)) if v == v else ""
                say(f"  {JOINT_NAMES[j]:<12} {v:>6.1f}%  {bar}")
                agg.append(dict(pool=pool, kind=kind, joint=j,
                                joint_name=JOINT_NAMES[j], n_traj=n,
                                mean_share_pct=v))
    pd.DataFrame(agg).to_csv(f"{OUT}/joint_shares_aggregated.csv", index=False)

    # ---------------- headline contrast ----------------
    say("")
    say("=" * 70)
    say("SHOULDER (J2) AND ELBOW (J4), best -> worst")
    say("=" * 70)

    def contrast(scope, label):
        b = scope[scope.kind == 'best']; w = scope[scope.kind == 'worst']
        nb, nw = b['stem'].nunique(), w['stem'].nunique()
        if nb == 0 or nw == 0:
            say(f"\n{label}: insufficient data (Best {nb}, Worst {nw})")
            return
        s_b, s_w = share_of(b, 2), share_of(w, 2)
        e_b, e_w = share_of(b, 4), share_of(w, 4)
        say(f"\n{label}  (Best n={nb}, Worst n={nw})")
        say(f"  Shoulder J2 : {s_b:5.1f}%  ->  {s_w:5.1f}%   "
            f"({s_w - s_b:+.1f} pts)")
        say(f"  Elbow    J4 : {e_b:5.1f}%  ->  {e_w:5.1f}%   "
            f"({e_w - e_b:+.1f} pts)")

    contrast(bw, "ALL trajectories (both pools pooled)")
    contrast(bw[bw.pool == 'fixed'], "FIXED pool only")
    contrast(bw[bw.pool == 'free'], "FREE pool only")

    say("")
    say("=" * 70)
    say("SAVED")
    say("=" * 70)
    say("  results/tables/joint_shares_per_trajectory.csv")
    say("  results/tables/joint_shares_aggregated.csv")


if __name__ == "__main__":
    main()
