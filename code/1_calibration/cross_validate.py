"""
Five-fold cross-validation of the calibration at four mass bounds.

Dissertation: Table 3 and Appendix D.

The +/-20 % bound was first chosen on one held-out trajectory. This script
repeats the choice on all 30 excitation trajectories and reports, for each bound,
  - the validation RMSE as mean +/- std over the folds
  - the 21 identified parameters per fold, whose spread shows which of them are
    well identified

It executes the first part of calibrate.py (model, preprocessing, residuals), so
the cross-validated model is the same model that gives the 0.530 N.m result.

Reads : data/calibration/*.csv.xz (raw recordings, see data/README.md)
Writes: rerun/calibration/calib_crossval.json
Time  : 20 fits, several hours
"""
import os, json
from pathlib import Path
import numpy as np

PROJECT = str(Path(__file__).resolve().parents[2])
SRC     = str(Path(__file__).resolve().with_name("calibrate.py"))
DATA    = f"{PROJECT}/data/calibration"
OUT     = f"{PROJECT}/rerun/calibration"
os.makedirs(OUT, exist_ok=True)
K       = 5
SEED    = 42
BOUNDS  = [0.10, 0.15, 0.20, 0.30]

# ---- import the calibration module without running its __main__ block ----
# calibrate.py executes at import (it is a script). To reuse its
# functions we exec it in a controlled namespace, but it will run the four
# calibrations on import. To avoid that, we read the file and cut it at the
# marker line before "RUN THE FOUR CALIBRATIONS".
src = open(SRC).read()
cut = src.find("# RUN THE FOUR CALIBRATIONS")
if cut == -1:
    cut = src.find("all_results=[]")
head = src[:cut]
# also stop before the baseline prints that need the val set, keep functions+model
ns = {'__file__': SRC}
exec(compile(head, SRC, 'exec'), ns)

model        = ns['model']
data         = ns['data']
arm_joint_ids= ns['arm_joint_ids']
arm_jids     = ns['arm_jids']
m_base       = ns['m_base']
lever0       = ns['lever0']
inertia0     = ns['inertia0']
preprocess_file = ns['preprocess_file']
apply_params    = ns['apply_params']
residuals_on    = ns['residuals_on']
CALIB_FILES     = ns['CALIB_FILES']
build_q, build_v = ns['build_q'], ns['build_v']
from scipy.optimize import least_squares

print(f"reusing model + functions from {SRC}")
print(f"baseline masses: {np.round(m_base,4)}")

# ---- pool all 30 trajectories (29 calib + 1 previously held-out) ----
paths = [os.path.join(DATA, f) for f in CALIB_FILES]
paths.append(os.path.join(DATA, 'validation_traj.csv.xz'))
paths = [p for p in paths if os.path.exists(p)]
print(f"pooled trajectories: {len(paths)}")

# preprocess each, keep per-trajectory arrays so folds split by trajectory
trajs = []
names = []
for p in paths:
    r = preprocess_file(p)
    if r is None:
        print("  skip (bad):", os.path.basename(p)); continue
    trajs.append(r); names.append(os.path.basename(p))
n = len(trajs)
print(f"usable: {n} trajectories\n")

# ---- k-fold split over trajectories ----
rng = np.random.RandomState(SEED)
order = rng.permutation(n)
folds = np.array_split(order, K)

theta0 = np.concatenate([m_base, np.full(7,0.5), np.full(7,0.3)])

def stack(idxs):
    Q  = np.vstack([trajs[i][0] for i in idxs])
    QD = np.vstack([trajs[i][1] for i in idxs])
    QDD= np.vstack([trajs[i][2] for i in idxs])
    TAU= np.vstack([trajs[i][3] for i in idxs])
    return Q, QD, QDD, TAU

summary = {}
param_store = {b: [] for b in BOUNDS}

for tol in BOUNDS:
    print("="*68)
    print(f"MASS BOUND +/-{int(tol*100)}%  ({K}-fold CV)")
    print("="*68)
    lb = np.concatenate([(1-tol)*m_base, np.zeros(7), np.zeros(7)])
    ub = np.concatenate([(1+tol)*m_base, np.full(7,5.0), np.full(7,5.0)])
    fold_rmse = []
    for k in range(K):
        val_idx = list(folds[k])
        tr_idx  = [i for i in order if i not in set(val_idx)]
        Qtr,QDtr,QDDtr,TAUtr = stack(tr_idx)
        Qv, QDv, QDDv, TAUv  = stack(val_idx)
        def resid(theta): return residuals_on(theta, Qtr,QDtr,QDDtr,TAUtr)
        res = least_squares(resid, theta0, bounds=(lb,ub), method='trf',
                            xtol=1e-8, ftol=1e-8, gtol=1e-8, max_nfev=400)
        th = res.x
        rv = np.sqrt(np.mean(residuals_on(th, Qv,QDv,QDDv,TAUv)**2))
        fold_rmse.append(rv)
        param_store[tol].append(th.copy())
        print(f"  fold {k+1}: val RMSE {rv:.4f} | status {res.status} | "
              f"val trajs {len(val_idx)}")
    fold_rmse = np.array(fold_rmse)
    summary[tol] = (fold_rmse.mean(), fold_rmse.std())
    print(f"  --> CV RMSE = {fold_rmse.mean():.4f} +/- {fold_rmse.std():.4f} N.m\n")

# ---- comparison table ----
print("#"*68)
print("CROSS-VALIDATED BOUND COMPARISON")
print("#"*68)
print(f"{'bound':<10}{'CV val RMSE (mean +/- std)':>34}")
print("-"*68)
for tol in BOUNDS:
    m,s = summary[tol]
    print(f"  +/-{int(tol*100):<6}{m:>18.4f}  +/- {s:.4f}")
print("#"*68)

# ---- identifiability: parameter spread across folds at the selected bound ----
SEL = 0.20
P = np.array(param_store[SEL])   # (K, 21)
labels = ([f"mass_j{i+1}" for i in range(7)] +
          [f"Fv_j{i+1}"  for i in range(7)] +
          [f"Fc_j{i+1}"  for i in range(7)])
print(f"\nIDENTIFIABILITY at +/-{int(SEL*100)}% "
      f"(parameter mean +/- std across {K} folds)")
print("-"*68)
print(f"{'parameter':<12}{'mean':>10}{'std':>10}{'CV%':>9}  assessment")
print("-"*68)
for j, lab in enumerate(labels):
    mu = P[:,j].mean(); sd = P[:,j].std()
    cv = 100*sd/abs(mu) if abs(mu) > 1e-6 else np.inf
    tag = ("well-identified" if cv < 10 else
           "moderate" if cv < 30 else "poorly identified")
    print(f"{lab:<12}{mu:>10.4f}{sd:>10.4f}{cv:>8.1f}%  {tag}")
print("-"*68)
print("well-identified: CV < 10%   moderate: 10-30%   poorly: > 30%")

# ---- save ----
out = {
  'k': K, 'seed': SEED, 'n_trajectories': n,
  'cv_rmse': {f"{int(b*100)}pct": {'mean': float(summary[b][0]),
                                    'std': float(summary[b][1])} for b in BOUNDS},
  'identifiability_20pct': {
      labels[j]: {'mean': float(P[:,j].mean()), 'std': float(P[:,j].std())}
      for j in range(21)},
  'fold_parameters_20pct': [p.tolist() for p in param_store[SEL]],
}
json.dump(out, open(f"{OUT}/calib_crossval.json",'w'), indent=2)
print(f"\nsaved: {OUT}/calib_crossval.json")
