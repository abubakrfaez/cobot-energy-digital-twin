"""
Check all 24 calibration fits in a few seconds.

Added for this repository. The dissertation used calibrate.py and cross_validate.py,
which need several hours.

With fixed centres of mass and inertia tensors the joint torques are linear in the 21
parameters (7 masses, 7 viscous and 7 Coulomb coefficients). Each fit is therefore a
bounded linear least-squares problem with one solution, and it can be solved directly.
This script builds the linear system from the same recordings with the same model and
preprocessing, solves the four calibrations and the 20 cross-validation fits, and compares
them with the published results in models/calibration.

Reads : data/calibration/*.csv.xz (raw recordings, see data/README.md)
        models/calibration/*.json
Writes: results/tables/calibration_check.csv
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import pinocchio as pin
from scipy.optimize import lsq_linear

PROJECT = Path(__file__).resolve().parents[2]
PUBLISHED = PROJECT/'models'/'calibration'
BOUNDS = [0.10, 0.15, 0.20, 0.30]

# model, builders and preprocessing come from calibrate.py, without its optimisation
source = Path(__file__).resolve().with_name('calibrate.py')
text = source.read_text(encoding='utf-8')
c = {'__file__': str(source)}
exec(compile(text[:text.index('print("\\nLoading trajectories')].replace('print(', '(lambda *a: None)('), str(source), 'exec'), c)
model, data = c['model'], c['data']
FILES = c['CALIB_FILES'] + ['validation_traj.csv.xz']


def linear_system(name):
    """normal equations of one recording: measured torque = A * parameters + constant"""
    Q, QD, QDD, TAU = c['preprocess_file'](f"{c['DATA_DIR']}/{name}")
    n = len(Q); index = [model.joints[j].idx_v for j in c['arm_joint_ids']]
    q = [c['build_q'](x) for x in Q]; v = [c['build_v'](x) for x in QD]; a = [c['build_v'](x) for x in QDD]
    torque = np.zeros((8, n, 7))                      # no link mass, then 1 kg on each link in turn
    for k in range(8):
        for i, joint in enumerate(c['arm_jids']):
            model.inertias[joint] = pin.Inertia(float(i == k - 1), c['lever0'][i], c['inertia0'][i])
        for s in range(n): torque[k, s] = pin.rnea(model, data, q[s], v[s], a[s])[index]
    A = np.zeros((7*n, 21))
    for i in range(7):
        A[:, i] = (torque[i + 1] - torque[0]).ravel()     # mass of link i
        A[i::7, 7 + i] = QD[:, i]                         # viscous friction of joint i
        A[i::7, 14 + i] = np.sign(QD[:, i])               # Coulomb friction of joint i
    b = (TAU - torque[0]).ravel()
    return n, A.T @ A, A.T @ b, b @ b


def fit(system, rows, bound):
    H = system[1][rows].sum(0); g = system[2][rows].sum(0); scale = 1/np.sqrt(np.diag(H))
    L = np.linalg.cholesky(H*np.outer(scale, scale)); m = c['m_base']
    low = np.concatenate([(1 - bound)*m, np.zeros(14)]); high = np.concatenate([(1 + bound)*m, np.full(14, 5.0)])
    return lsq_linear(L.T, np.linalg.solve(L, g*scale), bounds=(low/scale, high/scale), method='bvls', tol=1e-14, max_iter=1000).x*scale


def rmse(system, rows, x):
    n, H, g, bb = (s[rows].sum(0) for s in system)
    return np.sqrt((x @ H @ x - 2*x @ g + bb)/(7*n))


if __name__ == '__main__':
    missing = [f for f in FILES if not Path(c['DATA_DIR'], f).exists()]
    if missing: raise SystemExit(f"{len(missing)} recordings are missing in data/calibration. Download calibration_recordings_raw.tar, see data/README.md")
    with ProcessPoolExecutor() as pool: parts = list(pool.map(linear_system, FILES))
    system = [np.array(p) for p in zip(*parts)]
    out = []
    def compare(what, computed, published): out.append(dict(quantity=what, computed=computed, published=published, difference=abs(computed - published)))

    for bound in BOUNDS:
        p = json.load(open(PUBLISHED/f'calib_pinocchio_{round(100*bound)}pct.json')); x = fit(system, np.arange(29), bound)
        compare(f'calibration {round(100*bound)} %, training RMSE (N.m)', rmse(system, np.arange(29), x), p['rmse_train'])
        compare(f'calibration {round(100*bound)} %, held-out RMSE (N.m)', rmse(system, np.array([29]), x), p['rmse_validation'])
        y = np.concatenate([p['arrays'][k] for k in ('mass', 'Fv', 'Fc')]); worst = np.abs(x - y).argmax()
        compare(f'calibration {round(100*bound)} %, parameter that differs most', x[worst], y[worst])

    cv = json.load(open(PUBLISHED/'calib_crossval.json'))
    order = np.random.RandomState(cv['seed']).permutation(len(FILES)); folds = np.array_split(order, cv['k'])
    for bound in BOUNDS:
        x = [fit(system, np.array([i for i in order if i not in set(f)]), bound) for f in folds]
        r = [rmse(system, f, x[k]) for k, f in enumerate(folds)]; p = cv['cv_rmse'][f'{round(100*bound)}pct']
        compare(f'cross-validation {round(100*bound)} %, mean RMSE (N.m)', np.mean(r), p['mean'])
        compare(f'cross-validation {round(100*bound)} %, standard deviation (N.m)', np.std(r), p['std'])

    t = pd.DataFrame(out); t.to_csv(PROJECT/'results'/'tables'/'calibration_check.csv', index=False)
    print(t.to_string(index=False, float_format=lambda v: f'{v:.6f}' if v > 1e-4 or v == 0 else f'{v:.1e}'))
    print(f"\nlargest difference: {t.difference.max():.1e}")
    print("saved: results/tables/calibration_check.csv")
