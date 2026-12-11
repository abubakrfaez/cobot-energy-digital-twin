"""
Position of the selected candidate inside its pool of 1000.

Dissertation: Section 4.5 (attainable saving) and Appendix M, Table M.1.
The best-to-worst range is the width of a pool, not a saving, because nobody selects
the worst candidate on purpose. This script compares the white-box selection with the
median candidate, the pool mean and, in the free pool, the fastest candidate.

All values are predictions of the white-box model. The median candidates were not
executed on the robot. The measured energy of the executed selection is added for
reference.

Reads : data/candidates/candidates_all_ABLATION_V3.csv
        results/tables/per_trajectory.csv
Writes: results/tables/pool_positions.csv
"""
from pathlib import Path
import numpy as np, pandas as pd

PROJECT = str(Path(__file__).resolve().parents[2])
CANDS = f"{PROJECT}/data/candidates/candidates_all_ABLATION_V3.csv"
PT = f"{PROJECT}/results/tables/per_trajectory.csv"

c = pd.read_csv(CANDS)
# the file lists every free-pool candidate twice, once without the three scores
c = c.dropna(subset=['score_white']).drop_duplicates(subset=['task', 'pool', 'idx'])
c['task_id'] = c['task'].str.split('_').str[0]
pt = pd.read_csv(PT)

rows = []
for (task, pool), g in c.groupby(['task_id', 'pool']):
    sw = g['score_white'].values
    best, worst, med, mean = sw.min(), sw.max(), np.median(sw), sw.mean()
    r = dict(task=task, pool=pool, n=len(g), pred_best=best, pred_median=med,
             pred_mean=mean, pred_worst=worst,
             saving_vs_worst_pct=100 * (worst - best) / worst,
             saving_vs_median_pct=100 * (med - best) / med,
             saving_vs_mean_pct=100 * (mean - best) / mean,
             best_percentile=100 * (sw <= best).mean())
    if pool == 'free':
        fastest = g.loc[g['duration'].idxmin()]
        r['pred_fastest_white'] = fastest['score_white']
        r['saving_best_vs_fastest_pct'] = 100 * (fastest['score_white'] - best) / fastest['score_white']
        r['best_is_fastest'] = bool(fastest['score_white'] == best)
    # measured best (white selection) for the same task/pool, if executed
    m = pt[(pt.task == task) & (pt.pool == pool) & (pt.models.str.contains('white')) & (pt.kind == 'best')]
    r['E_meas_white_best'] = m['E_meas'].mean() if len(m) else np.nan
    rows.append(r)
d = pd.DataFrame(rows)
pd.set_option('display.width', 200)
print(d.round(1).to_string(index=False))
d.to_csv(f"{PROJECT}/results/tables/pool_positions.csv", index=False)
print("\nfixed pool: mean predicted saving of best vs median %.1f %%, vs mean %.1f %%, vs worst %.1f %%" % (
    d[d.pool == 'fixed'].saving_vs_median_pct.mean(), d[d.pool == 'fixed'].saving_vs_mean_pct.mean(),
    d[d.pool == 'fixed'].saving_vs_worst_pct.mean()))
print("free pool : mean predicted saving of best vs median %.1f %%, vs mean %.1f %%, vs worst %.1f %%" % (
    d[d.pool == 'free'].saving_vs_median_pct.mean(), d[d.pool == 'free'].saving_vs_mean_pct.mean(),
    d[d.pool == 'free'].saving_vs_worst_pct.mean()))
