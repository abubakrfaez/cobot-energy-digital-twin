"""
Is the learned residual partly an offset of the idle constant?

Dissertation: Sections 3.5 and 4.7, Appendix K.2, Table K.2.
For each of the 325 training recordings the idle power is taken from its own
stationary samples (same rule as in 01_measure_session.py). The residual is then
computed twice: with the 32.6 W constant used in training, and with the idle power of
the recording itself.

Reads : data/training/*.csv.xz (raw recordings, see data/README.md)
        data/processed/training_dataset_full.csv
Writes: results/tables/training_idle_offset.csv       one row per recording
        results/tables/training_idle_by_batch.csv     Table K.2
Without the raw recordings the script reads the published training_idle_offset.csv and
only writes Table K.2.
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.integrate import trapezoid

PROJECT = str(Path(__file__).resolve().parents[2])
RAW = f"{PROJECT}/data/training"
DATASET = f"{PROJECT}/data/processed/training_dataset_full.csv"
OUT = f"{PROJECT}/results/tables/training_idle_offset.csv"
P_IDLE = 32.6
VEL = [f'vel{i}' for i in range(1, 8)]

ds = pd.read_csv(DATASET).set_index('trajectory')
rows = []
for name, r in ds.iterrows():
    f = f"{RAW}/{name}.csv.xz"
    if not os.path.exists(f):
        continue
    df = pd.read_csv(f)
    t = df['t'].values
    P = df['base_voltage'].values * df['base_current'].values
    mv = np.abs(df[VEL].values).max(axis=1) > 0.02
    if mv.sum() < 5 or (~mv).sum() < 5:
        continue
    i0 = int(np.argmax(mv)); i1 = int(len(mv) - np.argmax(mv[::-1]))
    E_gross = float(trapezoid(P[i0:i1], t[i0:i1]))
    t_move = float(t[i1 - 1] - t[i0])
    P_own = float(np.median(P[~mv]))
    E_mech = float(r['E_mech'])
    rows.append(dict(trajectory=name, group=r['group'], dataset_duration=r['duration'],
                     t_move=t_move, P_idle_own=P_own, E_gross=E_gross, E_mech=E_mech,
                     Delta_dataset=r['Delta'],
                     Delta_32p6=E_gross - E_mech - P_IDLE * t_move,
                     Delta_own=E_gross - E_mech - P_own * t_move))
if rows:
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False)
else:
    print("no raw recordings in data/training, using the published table")
    d = pd.read_csv(OUT, float_precision='round_trip')
print(f"trajectories matched: {len(d)} of {len(ds)}")
print(f"own-tail idle power: mean {d.P_idle_own.mean():.2f} W, min {d.P_idle_own.min():.2f}, max {d.P_idle_own.max():.2f}")
print(f"Delta as trained (32.6 W): mean {d.Delta_32p6.mean():.1f} J ; per second {(d.Delta_32p6/d.t_move).mean():.2f} W")
print(f"Delta with own idle      : mean {d.Delta_own.mean():.1f} J ; per second {(d.Delta_own/d.t_move).mean():.2f} W ; std {d.Delta_own.std():.1f} J")
print(f"corr( Delta_32.6/t_move , P_idle_own - 32.6 ) = {np.corrcoef(d.Delta_32p6/d.t_move, d.P_idle_own-P_IDLE)[0,1]:.3f}")
print(f"corr( Delta_dataset , Delta_32p6 ) = {np.corrcoef(d.Delta_dataset, d.Delta_32p6)[0,1]:.3f}  (should be ~1 if the dataset used the same window)")
print(f"dataset duration vs motion window: mean difference {(d.dataset_duration-d.t_move).mean():+.2f} s")

# ---------------------------------------------------------------- Table K.2
order = ['rand1', 'rand2', 'add_batch1', 'add_batch2', 'new_F', 'new_H', 'new_I', 'new_J']
rows = []
for name, g in [(b, d[d.group == b]) for b in order] + [('All', d)]:
    rows.append(dict(batch=name, n=len(g), mean_motion_time_s=g.t_move.mean(), idle_mean_W=g.P_idle_own.mean(), idle_min_W=g.P_idle_own.min(),
                     idle_max_W=g.P_idle_own.max(), residual_32p6_J=g.Delta_32p6.mean(), residual_own_idle_J=g.Delta_own.mean()))
k2 = pd.DataFrame(rows); k2.to_csv(f"{PROJECT}/results/tables/training_idle_by_batch.csv", index=False)
print("\nTable K.2, idle power and residual by training batch")
print(k2.round(dict(mean_motion_time_s=1, idle_mean_W=2, idle_min_W=2, idle_max_W=2, residual_32p6_J=1, residual_own_idle_J=1)).to_string(index=False))
