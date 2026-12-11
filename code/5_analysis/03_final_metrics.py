"""
Accuracy, ranking, idle share, energy range and T6 results of the hardware session.

Dissertation: Sections 4.2 to 4.8.

Reads : results/tables/per_trajectory.csv (final table, T6 predictions matched)
Writes: results/tables/per_model_metrics.csv    accuracy and ranking per model
        results/tables/per_task_breakdown.csv   prediction and measurement per task
        results/tables/chapter4_summary.json    all numbers quoted in the text
        results/tables/chapter4_report.txt      the same numbers, readable

Names in the files: greedy = time-only, white = white-box, full = full grey-box.
T01, T02, T04, T05, T09, T11 = T1 to T6 in the dissertation.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

PROJECT = str(Path(__file__).resolve().parents[2])
P = f"{PROJECT}/results/tables"
P_IDLE = 32.6
MODELS = {'fixed': ['white', 'full'], 'free': ['greedy', 'white', 'full']}
d = pd.read_csv(f"{P}/per_trajectory.csv")
S, report = {}, []
def say(s=""):
    print(s); report.append(s)
def picked(model, pool, task=None):
    """recordings that this model selected"""
    s = d[(d.pool == pool) & d.models.str.contains(model)]
    return s if task is None else s[s.task == task]

# ---------------------------------------------------------------- 1. accuracy and ranking tables
rows = []
for pool in ['fixed', 'free']:
    for model in ['white', 'full', 'greedy']:
        if pool == 'fixed' and model == 'greedy': continue
        q = picked(model, pool); e = q.E_meas - q[f'pred_{model}']
        rows.append(dict(model=model, pool=pool, metric='prediction', mae=(e.abs()/q.E_meas*100).mean(),
             rmse=np.sqrt((e**2).mean()), bias=(e/q.E_meas*100).mean(), n=len(q), correct=np.nan, total=np.nan, mean_gap=np.nan))
        ok = 0; gaps = []
        for t, g in q.groupby('task'):
            b = g[g.kind == 'best'].E_meas.mean(); w = g[g.kind == 'worst'].E_meas.mean()
            if pd.notna(b) and pd.notna(w): ok += int(w > b); gaps.append(w - b)
        rows.append(dict(model=model, pool=pool, metric='ranking', mae=np.nan, rmse=np.nan, bias=np.nan, n=np.nan,
             correct=ok, total=len(gaps), mean_gap=np.mean(gaps)))
        S[f'mae_{model}_{pool}_pct'] = rows[-2]['mae']
        S[f'gap_{model}_{pool}_J'] = dict(mean=float(np.mean(gaps)), min=float(min(gaps)), max=float(max(gaps)))
metrics = pd.DataFrame(rows); metrics.to_csv(f"{P}/per_model_metrics.csv", index=False)

bt = []
for pool in ['fixed', 'free']:
    for t, g in d[d.pool == pool].groupby('task'):
        for model in ['white', 'full', 'greedy']:
            if pool == 'fixed' and model == 'greedy': continue
            s = g[g.models.str.contains(model)]
            for kind in ['best', 'worst']:
                k = s[s.kind == kind]
                if len(k): bt.append(dict(pool=pool, task=t, model=model, kind=kind, E_meas=k.E_meas.mean(), pred=k[f'pred_{model}'].mean(),
                                    err_pct=((k.E_meas - k[f'pred_{model}'])/k.E_meas*100).mean(), dur=k.dur.mean()))
pd.DataFrame(bt).to_csv(f"{P}/per_task_breakdown.csv", index=False)

say("recordings: %d (fixed pool %d, free pool %d)" % (len(d), (d.pool == 'fixed').sum(), (d.pool == 'free').sum()))
S['n_recordings'] = dict(total=len(d), fixed=int((d.pool == 'fixed').sum()), free=int((d.pool == 'free').sum()))

# ---------------------------------------------------------------- 2. ranking of the pairs (Section 4.2)
pairs = []
for pool in ['fixed', 'free']:
    for t, g in d[d.pool == pool].groupby('task'):
        for m in MODELS[pool]:
            s = g[g.models.str.contains(m)]; b = s[s.kind == 'best']; w = s[s.kind == 'worst']
            pairs.append((pool, t, frozenset(b.stem), frozenset(w.stem), w.E_meas.mean() > b.E_meas.mean()))
S['pairs'] = dict(total=len(pairs), ordered=int(sum(p[4] for p in pairs)), distinct=len({p[:4] for p in pairs}))
say("\nSECTION 4.2  ranking of the executed pairs")
say("  pairs ordered correctly: %(ordered)d of %(total)d (%(distinct)d distinct physical pairs)" % S['pairs'])
for pool in ['fixed', 'free']:
    say("  best-to-worst gap, white-box, %s pool: mean %.1f J (%.1f to %.1f)" % ((pool,) + tuple(S[f'gap_white_{pool}_J'].values())))

# ---------------------------------------------------------------- 3. accuracy (Section 4.3)
say("\nSECTION 4.3  mean absolute error (%)")
for pool in ['fixed', 'free']:
    say("  %-5s pool: " % pool + ", ".join("%s %.1f" % (m, S[f'mae_{m}_{pool}_pct']) for m in MODELS[pool]))
for m in ['white', 'full']:
    e = d[f'pred_{m}'] - d.E_meas
    S[f'over_prediction_{m}'] = dict(mean_J=float(e.mean()), runs=int((e > 0).sum()))
    say("  %s over-predicts by %.1f J on average and in %d of %d runs" % (m, e.mean(), (e > 0).sum(), len(d)))
both = d[d.models.str.contains('white') & d.models.str.contains('full')]
better = (both.E_meas - both.pred_full).abs() < (both.E_meas - both.pred_white).abs()
S['full_better_than_white'] = {pool: [int(better[both.pool == pool].sum()), int((both.pool == pool).sum())] for pool in ['fixed', 'free']}
say("  trajectories where the residual improves the prediction: fixed %d of %d, free %d of %d" % tuple(S['full_better_than_white']['fixed'] + S['full_better_than_white']['free']))

# ---------------------------------------------------------------- 4. idle dominance (Section 4.4)
say("\nSECTION 4.4  idle share of the measured energy (%)")
for pool in ['fixed', 'free']:
    s = d[d.pool == pool]
    S[f'idle_share_own_{pool}_pct'] = float((100*s.E_idle/s.E_meas).mean())
    S[f'idle_share_32p6_{pool}_pct'] = float((100*P_IDLE*s.dur/s.E_meas).mean())
    say("  %-5s pool: own idle power %.1f, constant 32.6 W %.1f" % (pool, S[f'idle_share_own_{pool}_pct'], S[f'idle_share_32p6_{pool}_pct']))

# ---------------------------------------------------------------- 5. energy range (Section 4.5)
say("\nSECTION 4.5  best-to-worst energy range (% of the worst)")
for pool in ['fixed', 'free']:
    r = {}
    for t, g in d[d.pool == pool].groupby('task'):
        b = g[g.kind == 'best'].E_meas.mean(); w = g[g.kind == 'worst'].E_meas.mean(); r[t] = float(100*(w - b)/w)
    S[f'range_{pool}_pct'] = dict(mean=float(np.mean(list(r.values()))), min=min(r.values()), max=max(r.values()), by_task=r)
    say("  %-5s pool: mean %.1f (%.0f to %.0f)" % (pool, S[f'range_{pool}_pct']['mean'], S[f'range_{pool}_pct']['min'], S[f'range_{pool}_pct']['max']))
a = picked('white', 'free', 'T01'); a = a[a.kind == 'best'].iloc[0]
b = picked('greedy', 'free', 'T01'); b = b[b.kind == 'best'].iloc[0]
S['T1_free_white_vs_time_only'] = dict(white_J=a.E_meas, white_s=a.dur, time_only_J=b.E_meas, time_only_s=b.dur, saving_pct=float(100*(b.E_meas - a.E_meas)/b.E_meas))
same = [t for t in d.task.unique() if set(picked('white', 'free', t).query("kind=='best'").stem) & set(picked('greedy', 'free', t).query("kind=='best'").stem)]
S['tasks_with_same_choice_as_time_only'] = len(same)
say("  T1 free pool: white-box %.1f J at %.2f s, time-only %.1f J at %.2f s, saving %.1f %%" % tuple(S['T1_free_white_vs_time_only'].values()))
fr = d[d.pool == 'free'].sort_values('dur')
S['energy_duration'] = dict(pearson=float(np.corrcoef(fr.dur, fr.E_meas)[0, 1]), spearman=float(spearmanr(fr.dur, fr.E_meas)[0]),
                            adjacent_inversions=int((np.diff(fr.E_meas.values) < 0).sum()), dur_min=fr.dur.min(), dur_max=fr.dur.max())
say("  free pool, energy against duration: Pearson %.3f, %d adjacent inversions, %.1f to %.1f s" % tuple(S['energy_duration'][k] for k in ['pearson', 'adjacent_inversions', 'dur_min', 'dur_max']))

# ---------------------------------------------------------------- 6. detailed task (Section 4.6.2)
say("\nSECTION 4.6.2  detailed task T6 (T11 in the files)")
S['t6_spearman'] = {}
for pool in ['fixed', 'free']:
    for m in MODELS[pool]:
        s = picked(m, pool, 'T11'); rho = float(spearmanr(s[f'pred_{m}'], s.E_meas)[0]); S['t6_spearman'][f'{m}_{pool}'] = [rho, len(s)]
        say("  %-5s pool, %-6s: Spearman %.2f (n=%d)" % (pool, m, rho, len(s)))
s = d[(d.task == 'T11') & (d.pool == 'fixed')]; e = (s.E_meas - s.pred_white).abs()
S['t6_fixed'] = dict(best_spread_J=float(np.ptp(s[s.kind == 'best'].E_meas)), worst_spread_J=float(np.ptp(s[s.kind == 'worst'].E_meas)), white_error_min_J=float(e.min()), white_error_max_J=float(e.max()))
say("  fixed pool: best three within %.1f J, worst three within %.1f J, white-box error %.1f to %.1f J" % tuple(S['t6_fixed'].values()))

# ---------------------------------------------------------------- 7. limitations (Section 4.8)
say("\nSECTION 4.8  idle power, fixed durations, mechanical energy")
ex = (d.P_idle - P_IDLE)*d.dur
S['session_idle'] = dict(min_W=d.P_idle.min(), max_W=d.P_idle.max(), mean_W=d.P_idle.mean(), runs_above_constant=int((d.P_idle > P_IDLE).sum()),
                         corr_with_temperature=float(np.corrcoef(d.P_idle, d.temp)[0, 1]), temp_min_C=d.temp.min(), temp_max_C=d.temp.max(),
                         excess_median_J=ex.median(), excess_mean_J=ex.mean(), excess_max_J=ex.max())
say("  idle power %.1f to %.1f W, mean %.1f, above 32.6 W in %d runs, correlation with motor temperature %.2f (%.0f to %.0f C)" % tuple(list(S['session_idle'].values())[:7]))
say("  idle energy above the constant: median %.0f J, mean %.0f J, maximum %.0f J" % tuple(list(S['session_idle'].values())[7:]))
sp = {t: float(100*np.ptp(g.dur)/g.dur.mean()) for t, g in d[d.pool == 'fixed'].groupby('task')}
S['fixed_duration_spread_pct'] = dict(min=min(sp.values()), max=max(sp.values()))
say("  duration spread within a fixed pool: %.1f to %.1f %%" % tuple(S['fixed_duration_spread_pct'].values()))
mech = d.E_meas - d.E_idle; pred = d.pred_white - d.pred_greedy; short = d.pred_greedy/P_IDLE - d.dur
S['mechanical'] = dict(measured_mean_J=mech.mean(), predicted_mean_J=pred.mean(), ratio=mech.mean()/pred.mean(), negative_estimates=int((mech < 0).sum()),
                       motion_window_shorter_s=short.mean(), motion_window_shorter_J=P_IDLE*short.mean())
say("  mechanical energy: measured %.0f J, predicted %.0f J, ratio %.2f, %d negative estimate" % tuple(list(S['mechanical'].values())[:4]))
say("  measured motion window shorter than planned by %.1f s, which is %.0f J at 32.6 W" % tuple(list(S['mechanical'].values())[4:]))

json.dump(S, open(f"{P}/chapter4_summary.json", "w"), indent=1, default=float)
open(f"{P}/chapter4_report.txt", "w").write("\n".join(report) + "\n")
say("\nsaved: results/tables/per_model_metrics.csv, per_task_breakdown.csv, chapter4_summary.json, chapter4_report.txt")
