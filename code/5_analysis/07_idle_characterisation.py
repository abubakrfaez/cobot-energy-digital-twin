"""
Idle power: the stationary recordings and the value of every session run.

Dissertation: Section 3.5 and Appendix K, Tables K.1 and K.3.

Table K.1 lists idle_close, idle_mid and idle_open as "Closed", "Half open" and "Open".
The names stand for the end, the middle and the start of a laboratory session.
idle_open_8_july is not part of Table K.1.

Reads : data/idle/*
        results/tables/per_trajectory.csv
Writes: results/tables/idle_recordings.csv   Table K.1
        results/tables/idle_per_run.csv      Table K.3
"""
from pathlib import Path
import numpy as np, pandas as pd

PROJECT = str(Path(__file__).resolve().parents[2])
OUT = f"{PROJECT}/results/tables"
P_IDLE = 32.6

# ---------------------------------------------------------------- Table K.1
rows = []
for name, phase, date, used in [('idle_close', 'end', '2026-07-08', 'yes'), ('idle_mid', 'middle', '2026-07-15', 'yes'),
                               ('idle_open', 'start', '2026-07-15', 'yes'), ('idle_open_8_july', 'start', '2026-07-08', 'no')]:
    r = pd.read_csv(f"{PROJECT}/data/idle/{name}.csv.xz")
    t = r.t_s.values; P = r.P_W.values
    edges = np.linspace(t[0], t[-1], int(t[-1] - t[0]) + 1); idx = np.searchsorted(t, edges)
    block = np.array([P[a:b].mean() for a, b in zip(idx[:-1], idx[1:]) if b > a]); q = len(P)//4
    rows.append(dict(recording=name, part_of_session=phase, date=date, in_table_K1=used, samples=len(r), duration_s=t[-1] - t[0], rate_hz=1/np.median(np.diff(t)), mean_W=P.mean(),
                     sd_samples_W=P.std(), sd_1s_means_W=block.std(), drift_W=P[-q:].mean() - P[:q].mean(), max_joint_speed=r.max_qd.max()))
k1 = pd.DataFrame(rows); k1.to_csv(f"{OUT}/idle_recordings.csv", index=False)
print("Table K.1, stationary recordings (rate_hz is 1 / median sample interval)")
print(k1.round(dict(duration_s=1, rate_hz=0, mean_W=2, sd_samples_W=3, sd_1s_means_W=3, drift_W=2)).to_string(index=False))

# ---------------------------------------------------------------- origin of the constant
c = pd.read_csv(f"{PROJECT}/data/idle/idle_constant_15_june.csv")
print(f"\nOrigin of the constant: first {len(c)} samples ({c.t_s.iloc[-1]:.2f} s) of a recording of 15 June 2026, mean {c.P_W.mean():.3f} W, used as {P_IDLE} W")

# ---------------------------------------------------------------- Table K.3
TASK = {'T01': 'T1', 'T02': 'T2', 'T04': 'T3', 'T05': 'T4', 'T09': 'T5', 'T11': 'T6'}
d = pd.read_csv(f"{OUT}/per_trajectory.csv")
k3 = pd.DataFrame(dict(task=d.task.map(TASK), pool=d.pool, models=d.models, extreme=d.kind, duration_s=d.dur, idle_W=d.P_idle,
                       temp_C=d.temp, idle_excess_J=(d.P_idle - P_IDLE)*d.dur, E_meas_J=d.E_meas, recording=d.stem))
k3 = k3.sort_values(['pool', 'task', 'extreme', 'models']).reset_index(drop=True)
k3.to_csv(f"{OUT}/idle_per_run.csv", index=False)
print("\nTable K.3, idle power of the 41 executed trajectories")
print(k3.drop(columns='recording').round(dict(duration_s=2, idle_W=2, temp_C=1, idle_excess_J=1, E_meas_J=1)).to_string(index=False))
print("\nsaved: results/tables/idle_recordings.csv and idle_per_run.csv")
