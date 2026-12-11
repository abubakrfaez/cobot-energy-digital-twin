"""
Sensitivity of the ranking to the convention used for mechanical energy.

Dissertation: Section 4.8 and Appendix J, Table J.1.
The white-box score uses the integral of |torque * velocity|. This script computes the
mechanical energy of the 60 selected candidates again, with the same calibrated model and
the same preprocessing as generate_candidates.py, under three conventions:
  E_abs    integral of |tau * qd|        adopted in the dissertation
  E_pos    integral of max(tau * qd, 0)  motoring power only
  E_signed integral of tau * qd          net work
and compares the order of the candidates within each task and pool.

Reads : data/candidates/lab_trajectories_ABLATION_V3.json
        models/gen3_2f85.urdf, models/calibration/calib_pinocchio_20pct.json
Writes: results/tables/mechanical_convention_60.csv        one row per candidate
        results/tables/mechanical_convention_by_task.csv   Table J.1
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import pinocchio as pin
from scipy.signal import butter, filtfilt
from scipy.stats import spearmanr

PROJECT = str(Path(__file__).resolve().parents[2])
URDF = f"{PROJECT}/models/gen3_2f85.urdf"
PARAMS = f"{PROJECT}/models/calibration/calib_pinocchio_20pct.json"
ABLATION_J = f"{PROJECT}/data/candidates/lab_trajectories_ABLATION_V3.json"
ARM_LINKS = ['gen3_shoulder_link', 'gen3_half_arm_1_link', 'gen3_half_arm_2_link',
             'gen3_forearm_link', 'gen3_spherical_wrist_1_link',
             'gen3_spherical_wrist_2_link', 'gen3_bracelet_link']

cal = json.load(open(PARAMS))
masses = np.array(cal['arrays']['mass']); Fv = np.array(cal['arrays']['Fv']); Fc = np.array(cal['arrays']['Fc'])
model = pin.buildModelFromUrdf(URDF); mdata = model.createData()
arm_joint_ids = [model.getJointId(f'gen3_joint_{i}') for i in range(1, 8)]
arm_jids = [model.frames[model.getFrameId(l)].parentJoint for l in ARM_LINKS]
for i, jid in enumerate(arm_jids):
    old = model.inertias[jid]
    model.inertias[jid] = pin.Inertia(masses[i], old.lever, old.inertia)

def build_q(a):
    q = pin.neutral(model)
    for k, jid in enumerate(arm_joint_ids):
        jm = model.joints[jid]; iq = jm.idx_q
        if jm.nq == 2: q[iq], q[iq+1] = np.cos(a[k]), np.sin(a[k])
        else: q[iq] = a[k]
    return q
def build_v(vv):
    v = np.zeros(model.nv)
    for k, jid in enumerate(arm_joint_ids): v[model.joints[jid].idx_v] = vv[k]
    return v
def tau_model(q_a, qd_a, qdd_a):
    tf = pin.rnea(model, mdata, build_q(q_a), build_v(qd_a), build_v(qdd_a))
    trbd = np.array([tf[model.joints[jid].idx_v] for jid in arm_joint_ids])
    return trbd + Fv*qd_a + Fc*np.sign(qd_a)

def compute(t, q):
    """Same preprocessing as compute_features_emech() in generate_candidates.py."""
    t = np.asarray(t, float); q = np.asarray(q, float)
    dt0 = float(np.median(np.diff(t))); n = max(int(round((t[-1]-t[0])/dt0))+1, 32)
    tu = np.linspace(t[0], t[-1], n)
    q = np.column_stack([np.interp(tu, t, q[:, j]) for j in range(7)]); t = tu
    dt = float(t[1]-t[0]); Fs = 1/dt; Wn = min(max(5.0/(Fs/2), 1e-4), 0.99)
    b, a = butter(3, Wn, 'low')
    qd = filtfilt(b, a, np.gradient(q, dt, axis=0), axis=0)
    qdd = filtfilt(b, a, np.gradient(qd, dt, axis=0), axis=0)
    tau = np.array([tau_model(q[k], qd[k], qdd[k]) for k in range(len(t))])
    p = tau*qd
    return dict(E_abs=float(np.trapezoid(np.abs(p).sum(1), t)),
                E_pos=float(np.trapezoid(np.clip(p, 0, None).sum(1), t)),
                E_signed=float(np.trapezoid(p.sum(1), t)),
                E_fric=float(np.trapezoid(((Fv*qd + Fc*np.sign(qd))*qd).sum(1), t)))

data = json.load(open(ABLATION_J))['trajectories']
rows = []
for tr in data:
    e = compute(tr['t'], tr['q'])
    rows.append(dict(task=tr['task'].split('_')[0], pool=tr['pool'],
                     models='+'.join(tr.get('models_selecting', [])),
                     kinds='+'.join(tr.get('kinds_selecting', [])),
                     E_mech_stored=tr.get('E_mech', np.nan), **e))
d = pd.DataFrame(rows)
d.to_csv(f"{PROJECT}/results/tables/mechanical_convention_60.csv", index=False)
print(d.round(2).to_string())
print("\nabs vs stored E_mech max diff:", float((d.E_abs - d.E_mech_stored).abs().max()))
rows = []
for (task, pool), g in d.groupby(['task', 'pool']):
    r = dict(task=task, pool=pool, n=len(g), E_abs=g.E_abs.mean(), E_pos=g.E_pos.mean(),
             E_signed=g.E_signed.mean(), E_fric=g.E_fric.mean(), rho_abs_pos=np.nan, rho_abs_signed=np.nan)
    if len(g) >= 3:
        r['rho_abs_pos'] = spearmanr(g.E_abs, g.E_pos)[0]
        r['rho_abs_signed'] = spearmanr(g.E_abs, g.E_signed)[0]
    rows.append(r)
by_task = pd.DataFrame(rows)
by_task.to_csv(f"{PROJECT}/results/tables/mechanical_convention_by_task.csv", index=False)
print("\nmean per task and pool (J), Spearman where three or more candidates are stored:")
print(by_task.round(2).to_string(index=False))
