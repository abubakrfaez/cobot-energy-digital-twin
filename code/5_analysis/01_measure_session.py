"""
Measure the energy of the 41 recorded trajectories of the hardware session.

Dissertation: Section 3.5 (idle rule), Chapter 4, Table K.3.
For each recording:
  power            = base voltage * base current
  motion window    = first to last sample with a joint faster than 0.02 rad/s
  measured energy  = integral of the power over the motion window
  idle power       = median power over all samples with no joint faster than 0.02 rad/s
  idle energy      = idle power * duration of the motion window

The predictions are read from the manifest that was written before the session.
For the detailed task T11 (T6 in the dissertation) the manifest holds several rows
with the same name. This script takes the first one. 02_identify_t6_recordings.py
then finds the right one.

Reads : data/ablation_session/*_ABL_*.csv.xz and ablation_predictions_manifest.csv
Writes: results/tables/per_trajectory_before_t6_match.csv
"""
import os, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.integrate import trapezoid

PROJECT = str(Path(__file__).resolve().parents[2])
LAB = f"{PROJECT}/data/ablation_session"
OUT = f"{PROJECT}/results/tables"
os.makedirs(OUT, exist_ok=True)
VEL = [f'vel{i}' for i in range(1,8)]
TAU = [f'tau{i}' for i in range(1,8)]
TMP = [f'temp{i}' for i in range(1,8)]

def measure(path):
    df = pd.read_csv(path)
    t = df['t'].values
    P = df['base_voltage'].values * df['base_current'].values
    mv = np.abs(df[VEL].values).max(axis=1) > 0.02
    if mv.sum() < 5:
        return dict(E_meas=float(trapezoid(P,t)), dur=float(t[-1]-t[0]),
                    P_idle=np.nan, E_idle=np.nan, tau_hold=np.nan, temp=np.nan)
    i0=int(np.argmax(mv)); i1=int(len(mv)-np.argmax(mv[::-1]))
    E_meas=float(trapezoid(P[i0:i1], t[i0:i1]))
    dur=float(t[i1-1]-t[i0])
    idle=~mv
    P_idle=float(np.median(P[idle])) if idle.sum()>5 else np.nan
    E_idle=P_idle*dur if not np.isnan(P_idle) else np.nan
    tau_hold=float(np.abs(df[TAU].values[idle]).mean(axis=0).sum()) if idle.sum()>5 else np.nan
    temp=float(df[TMP].values[idle].mean()) if (idle.sum()>5 and all(c in df for c in TMP)) else np.nan
    return dict(E_meas=E_meas, dur=dur, P_idle=P_idle, E_idle=E_idle,
                tau_hold=tau_hold, temp=temp)

def parse(fn):
    """T01_fixed_full_full_best_ABL_fixed.csv.xz -> name, task, pool, models, best or worst"""
    b=os.path.basename(fn).replace('.csv.xz','').replace('_ABL_fixed','').replace('_ABL_free','')
    p=b.split('_'); task=p[0]; pool=p[1]
    kind='best' if ('best' in b and 'worst' not in b) else ('worst' if ('worst' in b and 'best' not in b) else 'mixed')
    models=[m for m in ['greedy','white','full'] if m in b]
    return b, task, pool, models, kind

man=pd.read_csv(f"{LAB}/ablation_predictions_manifest.csv").set_index('name')
rows=[]
for f in sorted(glob.glob(f"{LAB}/*_ABL_*.csv.xz")):
    stem,task,pool,models,kind=parse(f)
    m=measure(f)
    pf=pw=pg=np.nan
    if stem in man.index:
        r=man.loc[stem]; r=r.iloc[0] if isinstance(r,pd.DataFrame) else r
        pf=r['pred_full_J']; pw=r['pred_white_J']; pg=r['pred_greedy_J']
    rows.append(dict(stem=stem,task=task,pool=pool,models=';'.join(models),
        kind=kind,**m,pred_full=pf,pred_white=pw,pred_greedy=pg))
d=pd.DataFrame(rows)
d.to_csv(f"{OUT}/per_trajectory_before_t6_match.csv",index=False)
print(d[['stem','E_meas','dur','P_idle','temp']].round(2).to_string(index=False))
print(f"\nrecordings: {len(d)} | fixed {sum(d.pool=='fixed')} | free {sum(d.pool=='free')}")
print("saved: results/tables/per_trajectory_before_t6_match.csv")
