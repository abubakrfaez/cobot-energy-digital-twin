"""
Compare the numbers printed in the dissertation with the values in this repository.

Each check holds a number as it is printed in the dissertation, the place where it is
printed, and the value computed from the files of this repository. A check passes when the
computed value rounds to the printed number.

Usage : python code/verify_dissertation_numbers.py          one line per section
        python code/verify_dissertation_numbers.py --all    every check
Reads : data/, models/ and results/tables. The result tables are published with the
        repository. Run code/reproduce_chapter4.py to compute them again.
Writes: results/tables/verification.csv
"""
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).resolve().parents[1]
TABLES = PROJECT/'results'/'tables'
P_IDLE = 32.6
TASK = {'T01': 'T1', 'T02': 'T2', 'T04': 'T3', 'T05': 'T4', 'T09': 'T5', 'T11': 'T6'}
CHECKS = []

def number(where, what, printed, computed):
    """passes when the computed value rounds to the printed number"""
    s = str(printed).replace(',', '').lstrip('+')
    mantissa, _, exponent = s.partition('e')
    tolerance = 0.5*10.0**(int(exponent or 0) - len(mantissa.partition('.')[2]))
    CHECKS.append(dict(section=where, quantity=what, dissertation=str(printed), repository=f"{float(computed):.6g}",
                       ok=bool(abs(float(computed) - float(s)) <= tolerance*(1 + 1e-6))))

def fact(where, what, printed, computed, ok):
    """for statements that are not a single rounded number"""
    CHECKS.append(dict(section=where, quantity=what, dissertation=str(printed), repository=str(computed), ok=bool(ok)))

def table(block):
    """rows of a table copied from the dissertation"""
    return [line.split() for line in block.strip().splitlines()]

def load(path): return json.load(open(PROJECT/path))
def read(name): return pd.read_csv(TABLES/name)

# =====================================================================
# Phase 1, calibration
# =====================================================================
cv = load('models/calibration/calib_crossval.json')
rmse = {b: cv['cv_rmse'][f'{b}pct'] for b in (10, 15, 20, 30)}
for b, mean, std, change in table("""
10 0.731 0.024 +0.191
15 0.579 0.009 +0.040
20 0.539 0.009 0.000
30 0.527 0.011 -0.013"""):
    number('Table 3', f'cross-validated RMSE at {b} %', mean, rmse[int(b)]['mean'])
    number('Table 3', f'standard deviation at {b} %', std, rmse[int(b)]['std'])
    number('Table 3', f'change against 20 %, at {b} %', change, rmse[int(b)]['mean'] - rmse[20]['mean'])

val = load('results/tables/calibration_validation.json')
number('Section 3.4', 'held-out torque RMSE, uncalibrated', '1.266', val['rmse_baseline'])
number('Section 3.4', 'held-out torque RMSE, calibrated', '0.530', val['rmse_calibrated'])
number('Section 3.4', 'improvement (%)', '58.2', val['improvement_pct'])
number('Section 3.4', 'trajectories in the fit', '29', load('models/calibration/calib_pinocchio_20pct.json')['n_calib_files'])

for name, mean, std, spread in table("""
mass_j1 1.6528 0.0000 0.0
mass_j2 1.3128 0.0734 5.6
mass_j3 0.9309 0.0000 0.0
mass_j4 0.9956 0.0162 1.6
mass_j5 0.5457 0.0065 1.2
mass_j6 0.5425 0.0000 0.0
mass_j7 1.2794 0.0000 0.0
Fc_j1 0.3248 0.0027 0.8
Fc_j2 0.1927 0.0020 1.0
Fc_j3 0.2525 0.0045 1.8
Fc_j4 0.1308 0.0009 0.7
Fc_j5 0.1663 0.0117 7.0
Fc_j6 0.2140 0.0048 2.2
Fc_j7 0.1630 0.0025 1.5
Fv_j1 0.3080 0.0549 17.8
Fv_j2 0.2325 0.0263 11.3
Fv_j3 0.1947 0.0313 16.1
Fv_j4 0.0519 0.0163 31.3
Fv_j5 0.4978 0.1419 28.5
Fv_j6 0.6142 0.1172 19.1
Fv_j7 0.3224 0.0470 14.6"""):
    p = cv['identifiability_20pct'][name]
    number('Appendix D', f'{name}, mean', mean, p['mean'])
    number('Appendix D', f'{name}, standard deviation', std, p['std'])
    number('Appendix D', f'{name}, variation (%)', spread, 100*p['std']/p['mean'])

# =====================================================================
# Phase 2, data set
# =====================================================================
data = pd.read_csv(PROJECT/'data/processed/training_dataset_full.csv')
number('Section 3.5', 'trajectories', '325', len(data))
for batch, n in table("""
rand1 50
rand2 50
add_batch1 50
add_batch2 39
new_H 50
new_I 50
new_J 32
new_F 4"""):
    number('Appendix E', f'trajectories in {batch}', n, (data.group == batch).sum())
low = data[data.Delta < 2.0]; kept = data[data.Delta >= 2.0]
number('Section 3.5', 'trajectories after the 2 J filter', '319', len(kept))
gross = data.Delta + data.E_mech + P_IDLE*data.duration
number('Section 3.5', 'correlation of duration with the residual, idle retained', '0.998', np.corrcoef(data.duration, gross - data.E_mech)[0, 1])
number('Section 3.5', 'correlation of duration with the residual, idle removed', '0.758', np.corrcoef(data.duration, data.Delta)[0, 1])
excluded = table("""
rand1_0 1.40
rand1_35 0.57
rand2_8 1.31
rand2_28 0.17
rand2_37 0.39
rand2_40 1.17""")
fact('Appendix G', 'names of the six excluded trajectories', ', '.join(r[0] for r in excluded), ', '.join(sorted(low.trajectory)), {r[0] for r in excluded} == set(low.trajectory))
for name, value in excluded: number('Appendix G', f'residual of {name} (J)', value, low.set_index('trajectory').Delta[name])
for what, printed, computed in [('shortest duration (s)', '11.3', low.duration.min()), ('longest duration (s)', '12.5', low.duration.max()),
                                ('smallest gross energy (J)', '392', gross[low.index].min()), ('largest gross energy (J)', '455', gross[low.index].max()),
                                ('smallest share of the residual (%)', '0.04', (100*low.Delta/gross[low.index]).min()), ('largest share of the residual (%)', '0.32', (100*low.Delta/gross[low.index]).max())]:
    number('Appendix G', f'excluded trajectories, {what}', printed, computed)

# =====================================================================
# Phase 3, residual network
# =====================================================================
meta = load('models/nn_meta_FINAL.json')
y = kept.Delta.values; index = np.arange(len(kept)); q = pd.qcut(y, 5, labels=False, duplicates='drop')
train, rest = train_test_split(index, test_size=0.30, random_state=42, stratify=q)
validation, test = train_test_split(rest, test_size=0.50, random_state=42, stratify=q[rest])
for what, n, part in [('training', 223, train), ('validation', 48, validation), ('test', 48, test)]: number('Section 3.6', f'{what} partition', n, len(part))
net = nn.Sequential(nn.Linear(52, 16), nn.ReLU(), nn.Dropout(0.2), nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1))
net.load_state_dict({k.removeprefix('net.'): v for k, v in torch.load(PROJECT/'models/nn_weights_FINAL.pt', map_location='cpu').items()}); net.eval()
scaler = pickle.load(open(PROJECT/'models/nn_scaler_FINAL.pkl', 'rb'))
number('Appendix F', 'input features', '52', len(meta['feature_cols']))
with torch.no_grad(): p = net(torch.tensor(scaler.transform(kept[meta['feature_cols']].values.astype(np.float32)), dtype=torch.float32)).numpy().ravel()
e = p[test] - y[test]
number('Appendix H.2', 'test RMSE of the deployed weights (J)', '7.65', np.sqrt((e**2).mean()))
number('Appendix H.2', 'test MAE (J)', '5.98', np.abs(e).mean())
number('Appendix H.2', 'test R2', '0.916', 1 - (e**2).sum()/((y[test] - y[test].mean())**2).sum())
number('Appendix H.2', 'RMSE of the mean baseline (J)', '26.46', np.sqrt(((y[test] - y[train].mean())**2).mean()))

arch = load('results/tables/architecture_comparison.json')
for name, params, v, vs, c, cs, t42, t, ts in table("""
52-8-1 433 7.03 0.33 8.90 3.68 8.75 8.66 0.54
52-16-8-1 993 6.00 0.17 7.80 3.50 7.65 8.25 0.33
52-32-16-1 2,241 5.71 0.06 7.83 3.42 8.45 8.34 0.32"""):
    a, b = arch['A'][name], arch['B'][name]
    for what, printed, computed in [('parameters', params, arch['params'][name]), ('validation RMSE, five seeds', v, np.mean(a['val'])), ('validation RMSE, deviation', vs, np.std(a['val'])),
                                    ('cross-validation RMSE', c, np.mean(b)), ('cross-validation RMSE, deviation', cs, np.std(b)), ('test RMSE, seed 42', t42, a['test'][0]),
                                    ('test RMSE, five seeds', t, np.mean(a['test'])), ('test RMSE, deviation', ts, np.std(a['test']))]:
        number('Table H.3', f'{name}, {what}', printed, computed)
for name, *folds in table("""
52-8-1 7.28 5.88 16.12 7.22 7.98
52-16-8-1 6.66 5.20 14.73 6.16 6.23
52-32-16-1 6.87 5.13 14.51 5.62 7.02"""):
    for k, f in enumerate(folds): number('Appendix H.3', f'{name}, fold {k + 1}', f, arch['B'][name][k])

low2 = load('results/tables/exclusion_threshold_check.json')
for model, r, m, r2, pmin, pmax, over, bias, mae in table("""
A 8.17 6.41 0.904 8.9 14.8 +10.4 +4.9 5.0
B 8.18 6.37 0.904 7.4 12.7 +8.6 +4.4 4.7"""):
    g = low2[model]
    for what, printed, computed in [('test RMSE', r, g['test_rmse']), ('test MAE', m, g['test_mae']), ('test R2', r2, g['test_r2']), ('smallest prediction on the six', pmin, min(g['six_pred'])),
                                    ('largest prediction on the six', pmax, max(g['six_pred'])), ('mean over-prediction on the six', over, g['six_mean_over_prediction']),
                                    ('bias on the lowest quintile', bias, g['lowest_quintile_bias']), ('MAE on the lowest quintile', mae, g['lowest_quintile_mae'])]:
        number('Tables G.1, G.2', f'model {model}, {what}', printed, computed)

# =====================================================================
# Phase 4, candidates and committed predictions
# =====================================================================
lab = load('data/candidates/lab_trajectories_ABLATION_V3.json')['trajectories']
manifest = pd.read_csv(PROJECT/'data/ablation_session/ablation_predictions_manifest.csv')
pools = pd.read_csv(PROJECT/'data/candidates/candidates_all_ABLATION_V3.csv').dropna(subset=['score_white'])
sizes = pools.groupby(['task', 'pool']).size()
fact('Section 4.1', 'twelve pools of 1,000 candidates', '12 x 1000', f'{len(sizes)} x {sizes.min()}', len(sizes) == 12 and (sizes == 1000).all())
number('Section 4.1', 'distinct selected trajectories', '60', len(lab))
t6 = [r for r in lab if r['task'].startswith('T11')]
number('Section 4.1', 'selected T6 trajectories', '29', len(t6))
number('Section 4.6.2', 'selected T6 trajectories, fixed pool', '18', sum(r['pool'] == 'fixed' for r in t6))
number('Section 4.6.2', 'selected T6 trajectories, free pool', '11', sum(r['pool'] == 'free' for r in t6))
raw = manifest.pred_full_J - manifest.pred_white_J
number('Section 3.1', 'smallest committed residual (J)', '1.1', raw.min())
number('Section 3.1', 'largest committed residual (J)', '39.4', raw.max())

# the predictions of the manifest, computed again with the published parameters and weights
source = (PROJECT/'code/4_generate_and_select/generate_candidates.py').read_text(encoding='utf-8')
head = source[:source.index('# 6. Generate + rank')]     # model, features and network, without the generation
scope = {'__file__': str(PROJECT/'code/4_generate_and_select/generate_candidates.py'), '__name__': 'head'}
exec(compile(head.replace('print(', '(lambda *a, **k: None)('), 'generate_candidates.py', 'exec'), scope)
difference, keys = [], ['full', 'white', 'greedy']
committed = {tuple(v) for v in manifest[[f'pred_{k}_J' for k in keys]].round(4).values}
for r in lab:
    c = scope['predict_candidate'](np.array(r['t']), np.array(r['q']))
    again = dict(greedy=c['E_idle_pred'], white=c['E_mech'] + c['E_idle_pred'], full=c['E_total_pred'])
    difference += [abs(again[k] - r[f'score_{k}']) for k in keys]
    fact('Section 4.1', f"manifest row of {r['task'][:3]} {r['pool']} {'+'.join(r['kinds_selecting'])} rank {r['rank']}", 'committed', 'same as the stored plan',
         tuple(round(r[f'score_{k}'], 4) for k in keys) in committed)
fact('Section 4.1', 'the 60 x 3 predictions, computed again from the stored paths', 'same', f'largest difference {max(difference):.1e} J', max(difference) < 1e-3)

# =====================================================================
# Chapter 4
# =====================================================================
d = read('per_trajectory.csv'); S = load('results/tables/chapter4_summary.json')
for what, printed, computed in [('recordings', '41', len(d)), ('recordings, fixed pool', '24', (d.pool == 'fixed').sum()), ('recordings, free pool', '17', (d.pool == 'free').sum()), ('T6 recordings', '10', (d.task == 'T11').sum())]:
    number('Section 4.1', what, printed, computed)
for what, printed, computed in [('pairs', '30', S['pairs']['total']), ('pairs ordered correctly', '30', S['pairs']['ordered']), ('distinct physical pairs', '22', S['pairs']['distinct']),
        ('gap, fixed pool (J)', '71.7', S['gap_white_fixed_J']['mean']), ('gap, fixed pool, smallest', '61.9', S['gap_white_fixed_J']['min']), ('gap, fixed pool, largest', '92.2', S['gap_white_fixed_J']['max']),
        ('gap, free pool (J)', '619.8', S['gap_white_free_J']['mean']), ('gap, free pool, smallest', '477', S['gap_white_free_J']['min']), ('gap, free pool, largest', '705', S['gap_white_free_J']['max'])]:
    number('Section 4.2', what, printed, computed)
for what, printed, computed in [('white-box error, fixed pool (%)', '2.7', S['mae_white_fixed_pct']), ('full grey-box error, fixed pool (%)', '3.4', S['mae_full_fixed_pct']),
        ('white-box error, free pool (%)', '3.6', S['mae_white_free_pct']), ('full grey-box error, free pool (%)', '6.7', S['mae_full_free_pct']), ('time-only error, free pool (%)', '13.0', S['mae_greedy_free_pct']),
        ('white-box over-prediction (J)', '4.9', S['over_prediction_white']['mean_J']), ('runs over-predicted by the white-box model', '29', S['over_prediction_white']['runs']),
        ('full grey-box over-prediction (J)', '18.6', S['over_prediction_full']['mean_J']), ('runs over-predicted by the full model', '38', S['over_prediction_full']['runs']),
        ('trajectories improved by the residual, fixed pool', '1', S['full_better_than_white']['fixed'][0]), ('trajectories selected by both, fixed pool', '4', S['full_better_than_white']['fixed'][1]),
        ('trajectories improved by the residual, free pool', '0', S['full_better_than_white']['free'][0]), ('trajectories selected by both, free pool', '11', S['full_better_than_white']['free'][1])]:
    number('Section 4.3', what, printed, computed)
for what, printed, key in [('own idle power, fixed pool', '89.1', 'idle_share_own_fixed_pct'), ('own idle power, free pool', '89.8', 'idle_share_own_free_pct'),
                           ('constant 32.6 W, fixed pool', '81.7', 'idle_share_32p6_fixed_pct'), ('constant 32.6 W, free pool', '84.8', 'idle_share_32p6_free_pct')]:
    number('Section 4.4', f'idle share (%), {what}', printed, S[key])
one = S['T1_free_white_vs_time_only']; line = S['energy_duration']
for what, printed, computed in [('range, fixed pool (%)', '17.9', S['range_fixed_pct']['mean']), ('range, fixed pool, smallest', '13', S['range_fixed_pct']['min']), ('range, fixed pool, largest', '20', S['range_fixed_pct']['max']),
        ('range, free pool (%)', '77.2', S['range_free_pct']['mean']), ('range, free pool, smallest', '71', S['range_free_pct']['min']), ('range, free pool, largest', '86', S['range_free_pct']['max']),
        ('tasks where white-box and time-only choose the same best trajectory', '5', S['tasks_with_same_choice_as_time_only']), ('T1, saving against the time-only rule (%)', '4.9', one['saving_pct']),
        ('T1, white-box energy (J)', '170.0', one['white_J']), ('T1, white-box duration (s)', '4.63', one['white_s']), ('T1, time-only energy (J)', '178.8', one['time_only_J']), ('T1, time-only duration (s)', '4.42', one['time_only_s']),
        ('correlation of energy and duration, free pool', '0.999', line['pearson'])]:
    number('Section 4.5', what, printed, computed)
share = read('joint_shares_aggregated.csv').set_index(['pool', 'kind', 'joint'])
for what, printed, computed in [('shoulder, best (%)', '60.0', share.mean_share_pct['free', 'best', 2]), ('elbow, best (%)', '18.4', share.mean_share_pct['free', 'best', 4]),
        ('shoulder, worst (%)', '39.6', share.mean_share_pct['free', 'worst', 2]), ('elbow, worst (%)', '38.2', share.mean_share_pct['free', 'worst', 4]),
        ('number of best selections', '10', share.n_traj['free', 'best', 2]), ('number of worst selections', '7', share.n_traj['free', 'worst', 2])]:
    number('Section 4.6.1', what, printed, computed)
for key, printed in [('white_fixed', '0.80'), ('full_fixed', '0.60'), ('greedy_free', '1.00'), ('white_free', '1.00'), ('full_free', '1.00')]: number('Section 4.6.2', f'T6 Spearman, {key}', printed, S['t6_spearman'][key][0])
number('Section 4.6.2', 'spread of the three best T6 recordings (J)', '5', S['t6_fixed']['best_spread_J'])
fact('Section 4.6.2', 'spread of the three worst T6 recordings (J)', 'within 8', f"{S['t6_fixed']['worst_spread_J']:.1f}", S['t6_fixed']['worst_spread_J'] <= 8)
number('Section 4.6.2', 'white-box error on these six, smallest (J)', '1', S['t6_fixed']['white_error_min_J'])
number('Section 4.6.2', 'white-box error on these six, largest (J)', '15', S['t6_fixed']['white_error_max_J'])

batches = read('training_idle_by_batch.csv').set_index('batch'); again = load('results/tables/retrain_on_own_idle.json')
for what, printed, computed in [('mean residual with 32.6 W (J)', '28.3', batches.residual_32p6_J['All']), ('mean residual with own idle power (J)', '11.4', batches.residual_own_idle_J['All']),
        ('test R2 with 32.6 W, five seeds', '0.90', again['constant_32p6']['test_r2']), ('test R2 with own idle power, five seeds', '0.60', again['own_idle']['test_r2']),
        ('improvement over the mean, 32.6 W (%)', '69', again['constant_32p6']['improvement_pct']), ('improvement over the mean, own idle power (%)', '37', again['own_idle']['improvement_pct']),
        ('lowest batch mean of the idle power (W)', '33.3', batches.idle_mean_W.drop('All').min()), ('highest batch mean of the idle power (W)', '36.3', batches.idle_mean_W.drop('All').max()),
        ('shortest duration, free pool (s)', '2.7', line['dur_min']), ('longest duration, free pool (s)', '25', line['dur_max']), ('adjacent inversions, free pool', '4', line['adjacent_inversions'])]:
    number('Section 4.7', what, printed, computed)

idle, mech, spread = S['session_idle'], S['mechanical'], S['fixed_duration_spread_pct']; J = read('mechanical_convention_by_task.csv')
for what, printed, computed in [('lowest idle power of the session (W)', '32.6', idle['min_W']), ('highest idle power (W)', '39.3', idle['max_W']), ('mean idle power (W)', '35.2', idle['mean_W']),
        ('runs above 32.6 W', '40', idle['runs_above_constant']), ('correlation with motor temperature', '-0.5', idle['corr_with_temperature']), ('lowest motor temperature (C)', '26', idle['temp_min_C']), ('highest motor temperature (C)', '36', idle['temp_max_C']),
        ('idle energy above the constant, typical run (J)', '20', idle['excess_median_J']), ('idle energy above the constant, mean (J)', '22', idle['excess_mean_J']), ('idle energy above the constant, largest (J)', '53', idle['excess_max_J']),
        ('runs with a negative mechanical estimate', '1', mech['negative_estimates']), ('spread of the fixed durations, smallest (%)', '1.0', spread['min']), ('spread of the fixed durations, largest (%)', '3.2', spread['max']),
        ('mechanical energy, measured (J)', '41', mech['measured_mean_J']), ('mechanical energy, predicted (J)', '59', mech['predicted_mean_J']), ('ratio of the two', '0.69', mech['ratio']),
        ('difference of the two (J)', '18', mech['predicted_mean_J'] - mech['measured_mean_J']), ('motion window shorter than planned (s)', '0.3', mech['motion_window_shorter_s']), ('the same in energy (J)', '9', mech['motion_window_shorter_J']),
        ('motoring energy per task, lowest mean (J)', '23', J.E_pos.min()), ('motoring energy per task, highest mean (J)', '33', J.E_pos.max()),
        ('absolute energy per task, lowest mean (J)', '47', J.E_abs.min()), ('absolute energy per task, highest mean (J)', '69', J.E_abs.max())]:
    number('Section 4.8', what, printed, computed)

# =====================================================================
# Appendices J to M
# =====================================================================
J['task'] = J.task.map(TASK); J = J.set_index(['task', 'pool'])
for task, pool, n, *v in table("""
T1 fixed 4 58.3 27.1 -4.1 4.6 0.80 0.40
T1 free 3 51.4 22.8 -5.8 3.0 1.00 0.50
T2 fixed 4 51.5 33.3 15.1 4.8 1.00 0.60
T2 free 2 47.0 29.9 12.9 2.6 - -
T3 fixed 3 65.9 31.2 -3.4 4.5 1.00 -0.50
T3 free 2 69.0 32.6 -3.8 4.1 - -
T4 fixed 4 60.9 30.5 0.1 5.3 1.00 0.40
T4 free 3 67.0 33.4 -0.2 4.0 1.00 1.00
T5 fixed 3 51.1 27.5 3.8 5.7 1.00 0.50
T5 free 3 56.0 25.0 -6.1 4.2 1.00 -1.00
T6 fixed 18 65.0 30.9 -3.2 5.0 0.97 0.11
T6 free 11 64.5 30.7 -3.1 4.5 0.98 0.47"""):
    number('Table J.1', f'{task} {pool}, candidates', n, J.n[task, pool])
    for column, printed in zip(['E_abs', 'E_pos', 'E_signed', 'E_fric', 'rho_abs_pos', 'rho_abs_signed'], v):
        if printed != '-': number('Table J.1', f'{task} {pool}, {column}', printed, J[column][task, pool])

K1 = read('idle_recordings.csv').set_index('recording')          # printed as Closed, Half open and Open
for name, *v in table("""
idle_close 665,029 300.0 33.52 0.089 0.073 +0.04 1.3e-5
idle_mid 253,019 120.0 31.90 0.076 0.065 +0.00 1.3e-5
idle_open 620,258 300.0 32.94 0.085 0.074 +0.06 5.0e-5"""):
    for column, printed in zip(['samples', 'duration_s', 'mean_W', 'sd_samples_W', 'sd_1s_means_W', 'drift_W', 'max_joint_speed'], v):
        number('Table K.1', f'{name}, {column}', printed, K1[column][name])

for batch, *v in table("""
rand1 50 11.6 33.61 32.00 35.64 15.7 3.8
rand2 50 11.6 33.33 32.14 34.53 13.9 5.4
add_batch1 50 16.3 33.99 32.33 35.98 53.7 31.7
add_batch2 39 18.3 34.16 32.31 35.81 62.6 34.7
new_F 4 30.5 34.27 32.78 36.68 60.1 11.2
new_H 50 4.2 35.32 33.42 37.04 13.6 2.2
new_I 50 5.3 36.02 34.37 37.63 20.5 2.6
new_J 32 5.2 36.27 34.47 38.41 20.0 1.0
All 325 10.6 34.59 32.00 38.41 28.3 11.4"""):
    for column, printed in zip(batches.columns, v): number('Table K.2', f'{batch}, {column}', printed, batches[column][batch])

# models: t = time-only, w = white-box, f = full grey-box
K3 = read('idle_per_run.csv')
K3['key'] = [(a, b, ''.join(s for s, m in zip('twf', ['greedy', 'white', 'full']) if m in c), e) for a, b, c, e in zip(K3.task, K3.pool, K3.models, K3.extreme)]
K3 = K3.set_index('key')
for task, pool, models, extreme, *v in table("""
T1 fixed f best 7.71 35.93 27.7 25.7 280.1
T1 fixed w best 7.90 36.08 26.5 27.5 280.1
T1 fixed f worst 7.84 37.59 28.1 39.1 358.0
T1 fixed w worst 7.81 36.62 27.2 31.4 342.0
T2 fixed f best 7.74 35.27 28.9 20.7 289.4
T2 fixed w best 7.67 35.08 28.4 19.0 279.0
T2 fixed f worst 7.85 39.31 29.2 52.7 353.5
T2 fixed w worst 7.78 37.56 28.7 38.6 347.8
T3 fixed f best 9.07 34.64 29.9 18.5 353.0
T3 fixed w best 9.03 34.40 29.4 16.3 328.9
T3 fixed wf worst 9.12 36.15 29.6 32.4 392.3
T4 fixed f best 8.39 36.17 30.5 30.0 309.3
T4 fixed w best 8.32 34.63 30.0 16.9 297.7
T4 fixed f worst 8.59 36.49 30.7 33.4 378.2
T4 fixed w worst 8.51 36.69 30.3 34.8 373.1
T5 fixed f best 9.53 35.16 31.3 24.4 364.8
T5 fixed w best 9.45 33.77 31.0 11.0 347.5
T5 fixed wf worst 9.58 34.91 31.1 22.1 439.7
T6 fixed wf best 8.78 33.94 31.7 11.7 321.0
T6 fixed f best 8.87 34.33 33.4 15.3 326.1
T6 fixed w best 8.79 34.04 32.6 12.7 322.7
T6 fixed wf worst 8.91 34.98 32.2 21.2 386.5
T6 fixed f worst 8.96 36.35 33.5 33.6 392.0
T6 fixed w worst 8.94 34.86 32.7 20.2 393.9
T1 free tf best 4.42 35.01 33.6 10.6 178.8
T1 free w best 4.63 35.86 33.9 15.1 170.0
T1 free twf worst 17.36 34.46 33.7 32.3 647.1
T2 free twf best 2.66 36.49 33.9 10.4 112.3
T2 free twf worst 22.27 32.57 34.0 -0.6 817.1
T3 free twf best 4.43 34.44 34.1 8.1 177.1
T3 free twf worst 22.93 33.56 34.2 21.9 856.6
T4 free twf best 3.50 36.70 34.3 14.3 137.5
T4 free wf worst 20.71 34.37 34.6 36.7 780.3
T4 free t worst 20.88 34.67 34.4 43.2 764.0
T5 free f best 6.43 33.49 34.9 5.8 252.5
T5 free tw best 6.17 34.28 34.7 10.3 252.6
T5 free twf worst 24.96 32.69 34.7 2.3 893.6
T6 free twf best 5.91 34.69 35.7 12.4 230.5
T6 free wf best 6.17 34.38 36.3 11.0 233.9
T6 free t best 6.14 34.76 36.0 13.3 245.5
T6 free twf worst 21.45 34.85 36.1 48.2 805.8"""):
    row = K3.loc[[(task, pool, models, extreme)]].iloc[0]
    for column, printed in zip(['duration_s', 'idle_W', 'temp_C', 'idle_excess_J', 'E_meas_J'], v): number('Table K.3', f'{task} {pool} {models} {extreme}, {column}', printed, row[column])

L = read('t6_identification.csv').set_index('name')
for name, *v in table("""
T11_fixed_full+white_full_best+white_best 1 2 0.032 - 9.09 8.78 334.3 344.2 296.2
T11_fixed_full+white_full_worst+white_worst 1 3 0.023 - 9.09 8.91 395.0 406.1 296.2
T11_fixed_full_full_best 4 4 0.032 0.34 9.09 8.87 336.4 343.9 296.2
T11_fixed_full_full_worst 4 5 0.055 0.57 9.09 8.96 377.3 405.3 296.2
T11_fixed_white_white_best 4 5 0.052 0.53 9.09 8.79 335.6 345.8 296.2
T11_fixed_white_white_worst 4 5 0.040 1.63 9.09 8.94 392.8 402.8 296.2
T11_free_full+greedy+white_full_best+greedy_best+white_best 4 4 0.019 0.48 6.10 5.91 245.3 249.6 198.8
T11_free_full+greedy+white_full_worst+greedy_worst+white_worst 5 5 0.029 0.80 21.82 21.45 800.4 837.5 711.4
T11_free_full+white_full_best+white_best 1 5 0.048 - 6.35 6.17 246.1 253.5 207.1
T11_free_greedy_greedy_best 1 5 0.051 - 6.35 6.14 254.3 259.2 207.0"""):
    for column, printed in zip(['n_candidates', 'matched_rank', 'rms_rad', 'second_best_rms', 'planned_dur', 'measured_dur', 'pred_white', 'pred_full', 'pred_greedy'], v):
        if printed != '-': number('Table L.1', f'{name}, {column}', printed, L[column][name])

M = read('pool_positions.csv'); M['task'] = M.task.map(TASK); M = M.set_index(['task', 'pool'])
for task, pool, *v in table("""
T1 fixed 283.2 304.6 306.0 355.5 20.3 7.0 7.5 - 280.1
T1 free 182.6 384.4 387.8 675.3 73.0 52.5 52.9 4.1 170.0
T2 fixed 282.8 305.7 306.4 351.9 19.6 7.5 7.7 - 279.0
T2 free 116.4 382.5 396.3 810.6 85.6 69.6 70.6 0.0 112.3
T3 fixed 341.9 365.5 367.1 411.4 16.9 6.5 6.9 - 328.9
T3 free 191.1 483.7 490.7 872.1 78.1 60.5 61.1 0.0 177.1
T4 fixed 305.9 330.7 332.6 383.7 20.3 7.5 8.0 - 297.7
T4 free 139.9 433.3 439.4 785.7 82.2 67.7 68.2 0.0 137.5
T5 fixed 337.5 373.1 373.7 432.2 21.9 9.5 9.7 - 347.5
T5 free 257.9 520.2 527.2 932.3 72.3 50.4 51.1 0.0 252.6
T6 fixed 333.7 356.4 357.7 400.9 16.8 6.4 6.7 - 321.8
T6 free 219.4 466.2 478.4 820.0 73.2 52.9 54.1 0.0 232.2"""):
    for column, printed in zip(['pred_best', 'pred_median', 'pred_mean', 'pred_worst', 'saving_vs_worst_pct', 'saving_vs_median_pct', 'saving_vs_mean_pct', 'saving_best_vs_fastest_pct', 'E_meas_white_best'], v):
        if printed != '-': number('Table M.1', f'{task} {pool}, {column}', printed, M[column][task, pool])
f = M.xs('fixed', level='pool')
for what, printed, computed in [('mean', '7.4', f.saving_vs_median_pct.mean()), ('smallest', '6.4', f.saving_vs_median_pct.min()), ('largest', '9.5', f.saving_vs_median_pct.max())]: number('Section 4.5', f'predicted saving against the median, {what} (%)', printed, computed)
number('Section 4.5', 'predicted saving against the pool mean (%)', '7.7', f.saving_vs_mean_pct.mean())

# =====================================================================
# Report
# =====================================================================
# one number is misprinted in the dissertation: Table G.2, by 0.1 J
KNOWN = {('Tables G.1, G.2', 'model A, smallest prediction on the six'): 'misprint in the dissertation, the value is 8.8'}
c = pd.DataFrame(CHECKS); c['note'] = [KNOWN.get((a, b), '') for a, b in zip(c.section, c.quantity)]
c.to_csv(TABLES/'verification.csv', index=False)
if '--all' in sys.argv: print(c.to_string(index=False), '\n')
g = c.groupby('section', sort=False).ok.agg(['sum', 'size'])
for section, (passed, total) in g.iterrows(): print(f"  {section:<16} {passed:>4} of {total}")
print(f"\n{c.ok.sum()} of {len(c)} checks agree with the dissertation")
for _, r in c[~c.ok].iterrows(): print(f"  {'known difference' if r.note else 'FAILED'}: {r.section}, {r.quantity}: dissertation {r.dissertation}, repository {r.repository} {r.note}")
sys.exit(0 if (c.ok | (c.note != '')).all() else 1)
