"""
Find out which planned candidate each surviving T6 recording contains.

Dissertation: Section 4.1 and Appendix L, Table L.1.

The generator selected 29 candidates for the detailed task (T11 in the files, T6 in
the dissertation). The session runner named the output files without a rank index, so
candidates with the same name overwrote each other and ten recordings remain.
For every surviving file this script compares the recorded joint positions with the
planned joint path of every candidate that has the same name, and takes the candidate
with the smallest RMS difference. The predictions of that candidate replace the ones
attached by 01_measure_session.py.

Reads : data/candidates/lab_trajectories_ABLATION_V3.json
        data/ablation_session/T11_*.csv.xz
        results/tables/per_trajectory_before_t6_match.csv
Writes: results/tables/t6_identification.csv
        results/tables/per_trajectory.csv   final table used by all later scripts
"""
import os, glob, json
from pathlib import Path
import numpy as np, pandas as pd

PROJECT = str(Path(__file__).resolve().parents[2])
ABLATION_J = f"{PROJECT}/data/candidates/lab_trajectories_ABLATION_V3.json"
LAB = f"{PROJECT}/data/ablation_session"
OUT = f"{PROJECT}/results/tables"
POS = [f'pos{i}' for i in range(1, 8)]
VEL = [f'vel{i}' for i in range(1, 8)]

def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))

def ang_diff(a, b):
    return wrap(a - b)

# ---- planned candidates, grouped by output file name ----
data = json.load(open(ABLATION_J))['trajectories']
by_name = {}
for k, tr in enumerate(data):
    task = tr['task'].split('_')[0]
    pool = tr['pool']
    models = '+'.join(tr.get('models_selecting', [tr.get('model', '?')]))
    kinds = '+'.join(tr.get('kinds_selecting', [tr.get('kind', '?')]))
    name = f"{task}_{pool}_{models}_{kinds}"
    by_name.setdefault(name, []).append(dict(
        manifest_index=k,
        rank_in_name=int(tr.get('rank', len(by_name.get(name, [])) + 1)),
        t=np.asarray(tr['t'], float), q=np.asarray(tr['q'], float),
        pred_full=tr.get('score_full', tr.get('E_total_pred', np.nan)),
        pred_white=tr.get('score_white', np.nan),
        pred_greedy=tr.get('score_greedy', np.nan),
        E_mech=tr.get('E_mech', np.nan)))

rows = []
for f in sorted(glob.glob(f"{LAB}/T11_*_ABL_*.csv.xz")):
    name = os.path.basename(f).replace('.csv.xz', '').replace('_ABL_fixed', '').replace('_ABL_free', '')
    cands = by_name.get(name, [])
    df = pd.read_csv(f)
    t = df['t'].values
    q_rec = df[POS].values
    mv = np.abs(df[VEL].values).max(axis=1) > 0.02
    if mv.sum() < 5 or not cands:
        print(f"{name}: no motion or no candidates"); continue
    i0 = int(np.argmax(mv)); i1 = int(len(mv) - np.argmax(mv[::-1]))
    # normalised time inside the motion window
    s_rec = (t[i0:i1] - t[i0]) / (t[i1 - 1] - t[i0])
    q_win = q_rec[i0:i1]
    best = None
    for c in cands:
        s_pl = (c['t'] - c['t'][0]) / (c['t'][-1] - c['t'][0])
        q_pl = np.column_stack([np.interp(s_rec, s_pl, wrap(c['q'][:, j])) for j in range(7)])
        rms = float(np.sqrt((ang_diff(q_win, q_pl) ** 2).mean()))
        c['rms'] = rms
        if best is None or rms < best['rms']:
            best = c
    ranked = sorted(cands, key=lambda c: c['rms'])
    second = ranked[1]['rms'] if len(ranked) > 1 else np.nan
    print(f"{name:66s} n_cand={len(cands)}  match rank {best['rank_in_name']}  "
          f"rms {best['rms']:.4f} rad  (next best {second:.4f})")
    rows.append(dict(file=os.path.basename(f), name=name, n_candidates=len(cands),
                     matched_rank=best['rank_in_name'], manifest_index=best['manifest_index'],
                     rms_rad=best['rms'], second_best_rms=second,
                     pred_full=best['pred_full'], pred_white=best['pred_white'],
                     pred_greedy=best['pred_greedy'], E_mech_planned=best['E_mech'],
                     planned_dur=float(best['t'][-1] - best['t'][0]),
                     measured_dur=float(t[i1 - 1] - t[i0])))

ident = pd.DataFrame(rows)
os.makedirs(OUT, exist_ok=True)
ident.to_csv(f"{OUT}/t6_identification.csv", index=False)

# ---- corrected per-trajectory table ----
pt = pd.read_csv(f"{OUT}/per_trajectory_before_t6_match.csv")
corr = pt.copy()
for _, r in ident.iterrows():
    m = corr['stem'] == r['name']
    for col in ['pred_full', 'pred_white', 'pred_greedy']:
        corr.loc[m, col] = r[col]
    corr.loc[m, 'matched_rank'] = r['matched_rank']
corr.to_csv(f"{OUT}/per_trajectory.csv", index=False)
print("\nsaved: results/tables/t6_identification.csv and per_trajectory.csv")
print("A matched_rank other than 1 for any T11 file means the prediction previously "
      "attached to that recording belonged to a different candidate.")
