"""
Generate the candidate pools, score them with three models and select the
trajectories for the robot.

Dissertation: Section 3.7 (Phase 4), Section 4.1, Appendices C.1 and I.

Six tasks, two pools of 1000 candidates each:
  free pool  : each segment is slowed by its own factor s ~ U(1, 2.5) above its
               fastest safe time, so the duration varies between candidates
  fixed pool : every candidate of a task has the same total duration
               (90th percentile of the geometric minimum times, kept in 8 to 12 s)

A candidate starts at q_start and passes through start -> [via] -> end. The start
posture is drawn over the full joint ranges, the waypoints are solved by damped
least squares, each joint-space segment is a quintic polynomial, and a random via
posture is added to half of the segments. Candidates that violate a safety
constraint are rejected.

Scores (dissertation name -> name in the code and in the files):
  time-only      greedy : P_idle * t
  white-box      white  : E_mech + P_idle * t
  full grey-box  full   : E_mech + max(Delta_NN, 0) + P_idle * t

Each model selects its best and worst candidate. For the detailed task T11 (T6 in
the dissertation) it selects the five best and the five worst. A candidate chosen
by several models is stored once, which leaves 60 trajectories.

Task names in the files: T01, T02, T04, T05, T09, T11 are T1 to T6 in the
dissertation.

Reads : models/gen3_2f85.urdf, models/calibration/calib_pinocchio_20pct.json,
        models/nn_*_FINAL.*
Writes: rerun/candidates/lab_trajectories_ABLATION_V3.json, candidates_all_
        ABLATION_V3.csv, tasks_summary_ABLATION_V3.csv. The published versions are
        in data/candidates and stay untouched, because they hold the predictions
        that were fixed before the measurement.
Time  : between one and two hours. A new run writes the published files again, byte by
        byte (checked with the package versions of requirements.txt)
"""
import json, os, pickle, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
import pinocchio as pin
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.stats import spearmanr

# ---------------------------------------------------------------- paths
PROJECT  = str(Path(__file__).resolve().parents[2])
URDF     = f"{PROJECT}/models/gen3_2f85.urdf"
PARAMS   = f"{PROJECT}/models/calibration/calib_pinocchio_20pct.json"
MODELDIR = f"{PROJECT}/models"
OUT_DIR  = f"{PROJECT}/rerun/candidates"   # the published predictions stay untouched
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------- config
SEED          = 42
N_PER_TASK    = 1000
MAX_TRIED     = 60 * N_PER_TASK
Q_START       = np.array([-0.0, 0.261, 3.14, -2.27, 0.0, 0.96, 1.57])
JOINT_LIMITS  = {2: (-2.41, 2.41), 4: (-2.66, 2.66), 6: (-2.23, 2.23)}
JOINT_MARGIN  = 0.15
N_POINTS      = 500
MAX_JOINT_VEL, MAX_JOINT_ACCEL = 1.2, 4.0
SINGULARITY_THRESHOLD = 0.02
P_IDLE        = 32.6

# full joint ranges for random start-posture seeding — SAFETY only.
# 2/4/6 are hardware-limited; continuous 1/3/5/7 sampled over one full
# turn [-pi, pi] (unwrap_to_prev folds them to the nearest branch, so
# this is a complete, non-redundant representation of the joint circle).
FULL_LIMITS = {0: (-np.pi, np.pi), 1: JOINT_LIMITS[2], 2: (-np.pi, np.pi),
               3: JOINT_LIMITS[4],  4: (-np.pi, np.pi), 5: JOINT_LIMITS[6],
               6: (-np.pi, np.pi)}

# free per-segment timing: s=1 fastest safe, upper bound is a SAMPLING
# limit (slow motion never violates safety), wide enough to give the
# twin rich temporal variance to rank.
S_RANGE       = (1.0, 2.5)
T_TARGET_BOUNDS = (8.0, 12.0)
N_FIXED         = 1000

SAFE = {'x_min': -0.80, 'x_max': 1.00,
        'y_min': -0.50, 'y_max': 0.50,
        'z_min':  0.20, 'z_max': 1.30}

CHECK_FRAMES = ['gen3_half_arm_2_link', 'gen3_forearm_link',
                'gen3_spherical_wrist_1_link', 'gen3_spherical_wrist_2_link',
                'gen3_bracelet_link', 'gen3_end_effector_link']
ARM_LINKS    = ['gen3_shoulder_link', 'gen3_half_arm_1_link',
                'gen3_half_arm_2_link', 'gen3_forearm_link',
                'gen3_spherical_wrist_1_link', 'gen3_spherical_wrist_2_link',
                'gen3_bracelet_link']

# --- self-collision (capsule model) ---------------------------------------
# Each link is a capsule (segment between consecutive frames) with the
# radius below. The smallest distance between two non-adjacent segments in
# the rest posture is 0.106 m and the largest sum of two radii is 0.070 m,
# so the rest posture passes.
# The radii are smaller than the real links (median distance of the surface
# from the segment 0.035 to 0.046 m, largest 0.063 m) and the gripper is not
# part of the model. The check finds links that cross. It does not guarantee
# a distance.
CAPSULE_LINKS = ['gen3_base_link', 'gen3_shoulder_link',
                 'gen3_half_arm_1_link', 'gen3_half_arm_2_link',
                 'gen3_forearm_link', 'gen3_spherical_wrist_1_link',
                 'gen3_spherical_wrist_2_link', 'gen3_bracelet_link',
                 'gen3_end_effector_link']
CAPSULE_RADII  = [0.035, 0.035, 0.032, 0.032, 0.028, 0.028, 0.028, 0.025]
SELF_SKIP      = 1     # skip pairs with |i-j| <= 1 (share a joint)

# =====================================================================
# 1. Industrial tasks — genuine manufacturing scenarios with REALISTIC
#    working distances (not short random hops). All waypoints inside the
#    safety envelope (Appendix C); radial reach from shoulder <= ~0.75 m.
# =====================================================================
TASK_REGIONS = [
 # T01 full-width conveyor transfer: 0.9 m lateral sweep, base-inertia
 {'name': 'T01_conveyor_transfer',
  'start': [0.50,  0.45, 0.25], 'end': [0.50, -0.45, 0.25]},
 # T02 floor-to-high-shelf palletising: 0.60 m vertical lift under gravity
 {'name': 'T02_high_shelf_palletizing',
  'start': [0.45,  0.00, 0.25], 'end': [0.45,  0.00, 0.85]},
 # T03 max-reach assembly: extension from 0.35 m to 0.72 m radius
 {'name': 'T03_max_reach_assembly',
  'start': [0.35,  0.00, 0.40], 'end': [0.72,  0.00, 0.40]},
 # T04 obstacle avoidance: arc over a 0.30 m-tall box edge
 {'name': 'T04_obstacle_avoidance',
  'start': [0.50,  0.35, 0.25], 'via': [0.50,  0.00, 0.60],
  'end':   [0.50, -0.35, 0.25]},
 # T05 linear welding pass: 0.60 m seam at constant height & depth
 {'name': 'T05_linear_welding',
  'start': [0.55,  0.30, 0.35], 'via': [0.55,  0.00, 0.35],
  'end':   [0.55, -0.30, 0.35]},
 # T06 diagonal transfer: combined 0.35 m lift + 0.80 m slew
 {'name': 'T06_diagonal_transfer',
  'start': [0.35,  0.40, 0.25], 'end': [0.60, -0.40, 0.60]},
 # T07 CNC machine tending: folded-arm work close to the base
 {'name': 'T07_cnc_tending',
  'start': [0.28,  0.28, 0.35], 'end': [0.28, -0.28, 0.35]},
 # T08 vertical wall/panel scan: 0.50 m x 0.40 m L-pass on the YZ plane
 {'name': 'T08_vertical_wall_scan',
  'start': [0.55,  0.30, 0.30], 'via': [0.55,  0.30, 0.70],
  'end':   [0.55, -0.30, 0.70]},
 # T09 180-degree base rotation: front station -> rear station, 0.90 m
 {'name': 'T09_base_rotation_180',
  'start': [0.50,  0.00, 0.35], 'end': [-0.50, 0.00, 0.35]},
 # T10 precision insertion approach: 0.45 m approach then bounded insert
 {'name': 'T10_precision_insertion',
  'start': [0.55,  0.25, 0.30], 'via': [0.55,  0.00, 0.30],
  'end':   [0.55, -0.05, 0.22]},
 # T11 DETAILED analysis task: rich multi-phase transfer (lift + slew +
 #     descend) — the deepest dynamic coupling, used for Best-5/Worst-5
 {'name': 'T11_deep_analysis_transfer',
  'start': [0.40,  0.40, 0.25], 'via': [0.58,  0.00, 0.65],
  'end':   [0.40, -0.40, 0.25]},
]
DETAILED_TASK = 'T11_deep_analysis_transfer'

# ---- the study uses five of these tasks + the detailed task -----------
_ABLATION_TASKS = {'T01_conveyor_transfer', 'T02_high_shelf_palletizing',
                   'T04_obstacle_avoidance', 'T05_linear_welding',
                   'T09_base_rotation_180', 'T11_deep_analysis_transfer'}
TASK_REGIONS = [t for t in TASK_REGIONS if t['name'] in _ABLATION_TASKS]
N_DEEP = 5   # the detailed task keeps its five best and five worst per model
print(f"{len(TASK_REGIONS)} tasks, detailed task = best-{N_DEEP}/worst-{N_DEEP}")
# -----------------------------------------------------------------------

# =====================================================================
# 2. Calibrated Pinocchio model
# =====================================================================
print("Loading calibrated Pinocchio...")
cal    = json.load(open(PARAMS))
masses = np.array(cal['arrays']['mass'])
Fv     = np.array(cal['arrays']['Fv'])
Fc     = np.array(cal['arrays']['Fc'])
model  = pin.buildModelFromUrdf(URDF)
mdata  = model.createData()
arm_joint_ids = [model.getJointId(f'gen3_joint_{i}') for i in range(1, 8)]
arm_jids = [model.frames[model.getFrameId(l)].parentJoint for l in ARM_LINKS]
for i, jid in enumerate(arm_jids):
    old = model.inertias[jid]
    model.inertias[jid] = pin.Inertia(masses[i], old.lever, old.inertia)
FRAME_IDS = {n: model.getFrameId(n) for n in CHECK_FRAMES}
EE_ID     = model.getFrameId('gen3_end_effector_link')
V_IDX     = [model.joints[jid].idx_v for jid in arm_joint_ids]
# capsule frame ids (None if a link is absent from this URDF)
CAP_FIDS  = [model.getFrameId(n) if model.existFrame(n) else None
             for n in CAPSULE_LINKS]

def build_q(a):
    q = pin.neutral(model)
    for k, jid in enumerate(arm_joint_ids):
        jm = model.joints[jid]; iq = jm.idx_q
        if jm.nq == 2: q[iq], q[iq+1] = np.cos(a[k]), np.sin(a[k])
        else:          q[iq] = a[k]
    return q

def build_v(vv):
    v = np.zeros(model.nv)
    for k, jid in enumerate(arm_joint_ids):
        v[model.joints[jid].idx_v] = vv[k]
    return v

def tau_model_fn(q_a, qd_a, qdd_a):
    tf   = pin.rnea(model, mdata, build_q(q_a), build_v(qd_a), build_v(qdd_a))
    trbd = np.array([tf[model.joints[jid].idx_v] for jid in arm_joint_ids])
    return trbd + Fv*qd_a + Fc*np.sign(qd_a)

# =====================================================================
# 3. IK (damped least squares) + branch unwrap
# =====================================================================
def solve_ik_dls(target, a_init, max_iter=200, eps=1e-3, lam=5e-2):
    a = a_init.copy(); target = np.asarray(target, dtype=float)
    for _ in range(max_iter):
        q = build_q(a)
        pin.forwardKinematics(model, mdata, q)
        pin.updateFramePlacements(model, mdata)
        err = target - mdata.oMf[EE_ID].translation
        if np.linalg.norm(err) < eps:
            return a, True
        pin.computeJointJacobians(model, mdata, q)
        J = pin.getFrameJacobian(model, mdata, EE_ID,
                                 pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, V_IDX]
        v = J.T @ np.linalg.solve(J @ J.T + (lam**2)*np.eye(3), err)
        n = np.linalg.norm(v)
        if n > 0.4: v *= 0.4 / n
        a = a + v
        for jn, (lo, hi) in JOINT_LIMITS.items():
            a[jn-1] = np.clip(a[jn-1], lo + JOINT_MARGIN, hi - JOINT_MARGIN)
    return a, False

def unwrap_to_prev(a, prev):
    a = a.copy()
    for c in (0, 2, 4, 6):
        a[c] = prev[c] + np.arctan2(np.sin(a[c] - prev[c]),
                                    np.cos(a[c] - prev[c]))
    return a

# =====================================================================
# 4. Trajectory construction & safety engine
# =====================================================================
def quintic(q0, q1, T, t):
    s = t / T; h = 6*s**5 - 15*s**4 + 10*s**3
    return q0 + (q1 - q0) * h[:, None]

def seg_T_min(dist):
    if dist < 1e-9: return 0.05
    return max(1.875 * dist / MAX_JOINT_VEL,
               np.sqrt(5.7735 * dist / MAX_JOINT_ACCEL))

def make_traj(task, rng, canonical=False, force_T=None, max_attempts=15):
    """Pure-random closed-loop candidate. Safety is the only constraint.
    Posture seed spans FULL_LIMITS; optional random via point per segment.

    Timing modes:
      force_T=None : FREE pool. Per-segment s ~ U(S_RANGE); each segment
                     independently slowed above its safety minimum.
      force_T=Tt   : FIXED pool. All segments stretched by a single factor
                     so the TOTAL duration equals Tt exactly. Requires
                     Tt >= sum(seg_T_min); otherwise returns feasible=False
                     with the geometry's minimum time so the caller can
                     decide (candidate whose geometry is too long for Tt is
                     dropped, never forced to break safety).

    Returns (t, q, scales, T_min_geom) or (None,None,None,T_min_geom/None).
    """
    keys = (['via'] if 'via' in task else []) + ['end']
    for _ in range(1 if canonical else max_attempts):
        if canonical:
            seed = Q_START.copy()
        else:
            seed = np.array([rng.uniform(*FULL_LIMITS[j]) for j in range(7)])
        a_s, ok = solve_ik_dls(task['start'], seed)
        if not ok: continue
        a_s = unwrap_to_prev(a_s, Q_START)
        chain, prev, ok_all = [a_s], a_s, True
        for key in keys:
            a, ok = solve_ik_dls(task[key], prev.copy())
            if not ok: ok_all = False; break
            a = unwrap_to_prev(a, prev); chain.append(a); prev = a
        if not ok_all: continue

        wps = [Q_START.copy()] + chain

        # random optional joint-space via point per segment (path shape)
        if not canonical:
            wps2 = [wps[0]]
            for k in range(len(wps) - 1):
                if rng.random() < 0.5:
                    mid = 0.5*(wps[k] + wps[k+1]) + rng.normal(0.0, 0.30, 7)
                    for jn, (lo, hi) in JOINT_LIMITS.items():
                        mid[jn-1] = np.clip(mid[jn-1], lo+JOINT_MARGIN,
                                            hi-JOINT_MARGIN)
                    wps2.append(mid)
                wps2.append(wps[k+1])
            wps = wps2

        # per-segment safety-minimum times + geometry total minimum
        tmins = [seg_T_min(np.max(np.abs(wps[s+1]-wps[s])))
                 for s in range(len(wps)-1)]
        T_min_geom = float(sum(tmins))

        if force_T is not None:
            # FIXED pool: single stretch factor to hit force_T exactly.
            # infeasible if the geometry cannot be slowed enough (i.e. its
            # fastest-safe total already exceeds the target) -> drop it.
            if force_T < T_min_geom - 1e-9:
                return None, None, None, T_min_geom
            k_stretch = force_T / T_min_geom
            seg_T = [tm * k_stretch for tm in tmins]
            scales = [float(k_stretch)] * len(tmins)
        else:
            # FREE pool: independent per-segment slowdown above minimum
            scales = [float(rng.uniform(*S_RANGE)) for _ in tmins]
            seg_T  = [tm * s for tm, s in zip(tmins, scales)]

        segs = []; t_off = 0.0; pps = N_POINTS // len(wps)
        for s in range(len(wps) - 1):
            tt = np.linspace(0, seg_T[s], pps)
            segs.append((tt + t_off, quintic(wps[s], wps[s+1], seg_T[s], tt)))
            t_off += seg_T[s]
        t = np.concatenate([s[0] if i == 0 else s[0][1:] for i, s in enumerate(segs)])
        q = np.vstack([s[1] if i == 0 else s[1][1:] for i, s in enumerate(segs)])
        return t, q, scales, T_min_geom
    return None, None, None, None

def _seg_seg_dist(p1, q1, p2, q2):
    """Minimum distance between segment p1-q1 and segment p2-q2."""
    d1, d2 = q1 - p1, q2 - p2; r = p1 - p2
    a = d1 @ d1; e = d2 @ d2; f = d2 @ r
    if a < 1e-12 and e < 1e-12: return np.linalg.norm(r)
    if a < 1e-12:
        s = 0.0; t = np.clip(f/e, 0, 1)
    else:
        c = d1 @ r
        if e < 1e-12:
            t = 0.0; s = np.clip(-c/a, 0, 1)
        else:
            b = d1 @ d2; den = a*e - b*b
            s = np.clip((b*f - c*e)/den, 0, 1) if den > 1e-12 else 0.0
            t = (b*s + f)/e
            if t < 0:   t = 0.0; s = np.clip(-c/a, 0, 1)
            elif t > 1: t = 1.0; s = np.clip((b - c)/a, 0, 1)
    return np.linalg.norm((p1 + d1*s) - (p2 + d2*t))

def self_collision(a):
    """True if any non-adjacent capsule pair is in contact. Uses the
    current frame placements — call after build_q/FK."""
    pts = [mdata.oMf[f].translation.copy() if f is not None else None
           for f in CAP_FIDS]
    nseg = len(pts) - 1
    for i in range(nseg):
        if pts[i] is None or pts[i+1] is None: continue
        for j in range(i + 1, nseg):
            if abs(i - j) <= SELF_SKIP: continue
            if pts[j] is None or pts[j+1] is None: continue
            d = _seg_seg_dist(pts[i], pts[i+1], pts[j], pts[j+1])
            if d < CAPSULE_RADII[i] + CAPSULE_RADII[j]:
                return True
    return False

def pose_safe(a):
    q = build_q(a)
    pin.forwardKinematics(model, mdata, q); pin.updateFramePlacements(model, mdata)
    for fid in FRAME_IDS.values():
        p = mdata.oMf[fid].translation
        if not (SAFE['x_min'] <= p[0] <= SAFE['x_max'] and
                SAFE['y_min'] <= p[1] <= SAFE['y_max'] and
                SAFE['z_min'] <= p[2] <= SAFE['z_max']):
            return False
    # self-collision uses the same FK we just computed
    if self_collision(a):
        return False
    return True

def near_sing(a):
    q = build_q(a)
    pin.computeJointJacobians(model, mdata, q)
    pin.framesForwardKinematics(model, mdata, q)
    J = pin.getFrameJacobian(model, mdata, EE_ID,
                             pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    return np.linalg.svd(J[:, :7], compute_uv=False)[-1] < SINGULARITY_THRESHOLD

def check_safe(t, q):
    qd  = np.gradient(q,  t, axis=0)
    qdd = np.gradient(qd, t, axis=0)
    if not (np.all(np.isfinite(qd)) and np.all(np.isfinite(qdd))): return False
    for jn, (lo, hi) in JOINT_LIMITS.items():
        c = jn - 1
        if q[:, c].min() < lo + JOINT_MARGIN or q[:, c].max() > hi - JOINT_MARGIN:
            return False
    if np.max(np.abs(qd))  > MAX_JOINT_VEL:   return False
    if np.max(np.abs(qdd)) > MAX_JOINT_ACCEL: return False
    # self-collision AND box at EVERY sample (a point can dip below z_min
    # or contact between sparse checks — both gates are now dense);
    # singularity check subsampled (it varies smoothly)
    for k in range(len(q)):
        qk = build_q(q[k])
        pin.forwardKinematics(model, mdata, qk)
        pin.updateFramePlacements(model, mdata)
        if self_collision(q[k]): return False
        for fid in FRAME_IDS.values():
            p = mdata.oMf[fid].translation
            if not (SAFE['x_min'] <= p[0] <= SAFE['x_max'] and
                    SAFE['y_min'] <= p[1] <= SAFE['y_max'] and
                    SAFE['z_min'] <= p[2] <= SAFE['z_max']):
                return False
    for k in range(0, len(q), 10):
        if near_sing(q[k]): return False
    return True

# ---- feature extraction and mechanical energy from planned kinematics ----
def compute_features_emech(t, q):
    # Resample onto a uniform time grid before differentiating.
    # The generated time vector is non-uniform because every path
    # segment carries its own time scale. Passing a scalar spacing to
    # np.gradient, and applying filtfilt, both assume uniform sampling,
    # which inflates the derivatives wherever the true spacing exceeds
    # the median. Resampling makes the whole pipeline self-consistent.
    _dt = float(np.median(np.diff(t)))
    _n = max(int(round((t[-1] - t[0]) / _dt)) + 1, 32)
    _tu = np.linspace(t[0], t[-1], _n)
    q = np.column_stack([np.interp(_tu, t, np.asarray(q)[:, _j])
                         for _j in range(7)])
    t = _tu
    dt = float(t[1] - t[0]); Fs = 1/dt
    Wn = min(max(5.0/(Fs/2), 1e-4), 0.99)
    b, a = butter(3, Wn, 'low')
    qd  = filtfilt(b, a, np.gradient(q,  dt, axis=0), axis=0)
    qdd = filtfilt(b, a, np.gradient(qd, dt, axis=0), axis=0)
    N = len(t); tau_all = np.zeros((N, 7))
    for n in range(N): tau_all[n] = tau_model_fn(q[n], qd[n], qdd[n])
    E_mech = np.trapezoid(np.abs(tau_all*qd).sum(axis=1), t)
    feats = {}; total_dist = 0.0
    for j in range(7):
        absqd = np.abs(qd[:, j]); absqdd = np.abs(qdd[:, j])
        dist  = np.trapezoid(absqd, t)
        work  = np.trapezoid(np.abs(tau_all[:, j]*qd[:, j]), t)
        feats[f'j{j+1}_mean_qd']  = absqd.mean();  feats[f'j{j+1}_max_qd']  = absqd.max()
        feats[f'j{j+1}_mean_qdd'] = absqdd.mean(); feats[f'j{j+1}_max_qdd'] = absqdd.max()
        feats[f'j{j+1}_dist']     = dist;          feats[f'j{j+1}_mean_tau'] = np.abs(tau_all[:, j]).mean()
        feats[f'j{j+1}_work']     = work;          total_dist += dist
    feats['duration'] = t[-1]-t[0]; feats['E_mech_total'] = E_mech
    feats['total_dist'] = total_dist
    return feats, E_mech

# =====================================================================
# 5. Frozen residual network (52 -> 16 -> 8 -> 1)
# =====================================================================
meta = json.load(open(f"{MODELDIR}/nn_meta_FINAL.json"))
feature_cols = meta['feature_cols']; P = len(feature_cols)
class Net(nn.Module):
    def __init__(self, p, h1, h2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(p, h1), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 1))
    def forward(self, x): return self.net(x)
net = Net(P, 16, 8)
net.load_state_dict(torch.load(f"{MODELDIR}/nn_weights_FINAL.pt", map_location='cpu'))
net.eval()
with open(f"{MODELDIR}/nn_scaler_FINAL.pkl", 'rb') as f: sc = pickle.load(f)

def predict_candidate(t, q):
    feats, E_mech = compute_features_emech(t, q)
    fv = np.array([feats[f] for f in feature_cols], dtype=np.float32)
    with torch.no_grad():
        d = net(torch.tensor(sc.transform(fv.reshape(1, -1)),
                             dtype=torch.float32)).item()
    delta  = float(max(d, 0.0)); dur = float(t[-1] - t[0])
    return {'E_mech': float(E_mech), 'Delta_pred': delta,
            'E_idle_pred': float(P_IDLE*dur), 'duration': dur,
            'E_total_pred': float(E_mech + delta + P_IDLE*dur)}

# =====================================================================
# 6. Generate + rank
# =====================================================================
rng = np.random.default_rng(SEED)
lab_tasks, summary_rows, all_cand_rows = [], [], []
lab_tasks_free = []
lab_ablation = []   # three-model ablation picks
t_start = time.time()

print(f"\n{'='*68}")
print(f"THREE-MODEL ABLATION generation (safety-only, seed={SEED})")
print(f"  FIXED pool: white (E_mech+P_idle*t) vs full (+Delta_NN)")
print(f"  FREE  pool: greedy (P_idle*t) vs white vs full")
print(f"  detailed task T11: best-{N_DEEP}/worst-{N_DEEP};  P_idle={P_IDLE} W")
print(f"{'='*68}")

for ti, task in enumerate(TASK_REGIONS):
    is_deep = (task['name'] == DETAILED_TASK)
    print(f"\n[{ti+1}/{len(TASK_REGIONS)}] {task['name']}"
          f"{'   *** DETAILED ***' if is_deep else ''}")

    # =============================================================
    # POOL A — FREE timing (s~U(1,2.5)): accuracy over a realistic
    #          duration range, all inside the network's trust region.
    # =============================================================
    free, tried, tmin_geoms = [], 0, []
    while len(free) < N_PER_TASK and tried < MAX_TRIED:
        tried += 1
        t, q, scales, tmg = make_traj(task, rng)
        if t is None or not check_safe(t, q): continue
        try:    pred = predict_candidate(t, q)
        except Exception: continue
        free.append({'t': t, 'q': q, 'seg_scales': scales, **pred})
        tmin_geoms.append(tmg)
        if len(free) % 250 == 0:
            print(f"    [free] {len(free)}/{N_PER_TASK}  (tried {tried}, "
                  f"accept {100*len(free)/tried:.0f}%, {time.time()-t_start:.0f}s)")

    if len(free) < 100:
        print(f"    !! free pool only {len(free)} after {tried}, skipped")
        summary_rows.append({'task': task['name'], 'n_cands': len(free),
                             'status': 'SKIPPED'})
        continue

    # target duration for the FIXED pool: p90 of geometry minimum times,
    # clamped into the training-dense band [8,12]s. Guarantees >=90% of
    # geometries can be slowed (not sped) to hit it -> s>=1 stays safe.
    T_target = float(np.clip(np.percentile(tmin_geoms, 90), *T_TARGET_BOUNDS))
    print(f"    T_target = {T_target:.2f}s "
          f"(p90 geom-min={np.percentile(tmin_geoms,90):.2f}s, "
          f"clamped to {T_TARGET_BOUNDS})")

    # =============================================================
    # POOL B — FIXED duration == T_target for every candidate, so
    #          P_idle*t is constant and drops out of the ranking:
    #          the order is driven purely by E_mech + Delta (geometry).
    # =============================================================
    fixed, ftried, fdrop = [], 0, 0
    while len(fixed) < N_FIXED and ftried < MAX_TRIED:
        ftried += 1
        t, q, scales, tmg = make_traj(task, rng, force_T=T_target)
        if t is None:                      # geometry too long for T_target
            fdrop += 1; continue
        if not check_safe(t, q): continue
        try:    pred = predict_candidate(t, q)
        except Exception: continue
        fixed.append({'t': t, 'q': q, 'seg_scales': scales, **pred})
        if len(fixed) % 250 == 0:
            print(f"    [fixed@{T_target:.1f}s] {len(fixed)}/{N_FIXED}  "
                  f"(tried {ftried}, dropped {fdrop}, {time.time()-t_start:.0f}s)")

    if len(fixed) < 100:
        print(f"    !! fixed pool only {len(fixed)} after {ftried}, "
              f"free pool saved, fixed pool marked partial")

    # ---- rank & record BOTH pools ----
    free.sort(key=lambda x: x['E_total_pred'])
    ef = np.array([c['E_total_pred'] for c in free])
    emf = np.array([c['E_mech'] for c in free])
    df_ = np.array([c['duration'] for c in free])
    rho_free = spearmanr(ef, df_).correlation

    for idx, c in enumerate(free):
        all_cand_rows.append({'task': task['name'], 'pool': 'free', 'idx': idx,
            's_mean': float(np.mean(c['seg_scales'])), 'duration': c['duration'],
            'E_mech': c['E_mech'], 'Delta_pred': c['Delta_pred'],
            'E_idle_pred': c['E_idle_pred'], 'E_total_pred': c['E_total_pred']})

    def pack(c, kind, rank, pool):
        return {'task': task['name'], 'pool': pool, 'kind': kind, 'rank': rank,
                't': c['t'].tolist(), 'q': c['q'].tolist(),
                'seg_scales': c['seg_scales'], 'E_mech': c['E_mech'],
                'Delta_pred': c['Delta_pred'], 'E_idle_pred': c['E_idle_pred'],
                'E_total_pred': c['E_total_pred'], 'duration': c['duration']}

    row = {'task': task['name'], 'status': 'OK', 'T_target': T_target,
           'n_free': len(free), 'n_fixed': len(fixed),
           'free_best_J': free[0]['E_total_pred'],
           'free_worst_J': free[-1]['E_total_pred'],
           'free_Emech_std': float(emf.std()),
           'free_rho_Etotal_dur': float(rho_free)}

    if len(fixed) >= 100 and len(free) >= 100:
        # ============================================================
        # THREE-MODEL ABLATION SELECTION
        #   greedy : rank by P_idle * duration          (time only)
        #   white  : rank by E_mech + P_idle * duration (white-box)
        #   full   : rank by E_mech + Delta + P_idle*t  (grey-box)
        # For each candidate we already have E_mech, Delta_pred,
        # E_idle_pred (= P_idle * duration) from predict_candidate.
        # ------------------------------------------------------------
        # FIXED pool: greedy is meaningless (constant time), so we take
        #   white vs full only.
        # FREE pool: time varies, so all three (greedy vs white vs full).
        # Detailed task T11: best-N_DEEP / worst-N_DEEP; others best/worst.
        # ============================================================
        def key_greedy(c): return c['E_idle_pred']                       # P_idle*t
        def key_white(c):  return c['E_mech'] + c['E_idle_pred']
        def key_full(c):   return c['E_mech'] + c['Delta_pred'] + c['E_idle_pred']

        n_keep = N_DEEP if is_deep else 1

        def extract(pool_list, keyfn, model_name, pool_name):
            ranked = sorted(pool_list, key=keyfn)
            picks = []
            for r in range(n_keep):
                b = pack(ranked[r],       f'{model_name}_best',  r+1, pool_name)
                w = pack(ranked[-(r+1)],  f'{model_name}_worst', r+1, pool_name)
                b['model'] = model_name; w['model'] = model_name
                # store all three model scores for later audit
                for rec, cand in ((b, ranked[r]), (w, ranked[-(r+1)])):
                    rec['score_greedy'] = float(key_greedy(cand))
                    rec['score_white']  = float(key_white(cand))
                    rec['score_full']   = float(key_full(cand))
                picks.extend([b, w])
            return picks

        # FIXED: white + full
        for keyfn, mname in [(key_white, 'white'), (key_full, 'full')]:
            for rec in extract(fixed, keyfn, mname, 'fixed'):
                lab_ablation.append(rec)
        # FREE: greedy + white + full
        for keyfn, mname in [(key_greedy, 'greedy'),
                             (key_white, 'white'), (key_full, 'full')]:
            for rec in extract(free, keyfn, mname, 'free'):
                lab_ablation.append(rec)

        # also keep the full candidate table for the record
        for pool_name, pool_list in [('fixed', fixed), ('free', free)]:
            ranked = sorted(pool_list, key=key_white)
            for idx, c in enumerate(ranked):
                all_cand_rows.append({'task': task['name'], 'pool': pool_name,
                    'idx': idx, 's_mean': float(np.mean(c['seg_scales'])),
                    'duration': c['duration'], 'E_mech': c['E_mech'],
                    'Delta_pred': c['Delta_pred'], 'E_idle_pred': c['E_idle_pred'],
                    'score_greedy': float(key_greedy(c)),
                    'score_white':  float(key_white(c)),
                    'score_full':   float(key_full(c))})
        row.update({'n_free': len(free), 'n_fixed': len(fixed)})
        summary_rows.append(row)
        print(f"    selected: FIXED white/full + FREE greedy/white/full "
              f"({'best-'+str(n_keep)+'/worst-'+str(n_keep)})")

# ---- deduplicate: a candidate chosen by several models is executed once,
#      with all selecting models recorded, so the hardware run is shorter
#      without losing any comparison information.
def _sig(rec):
    q0 = rec['q'][0] if rec['q'] else []
    qn = rec['q'][-1] if rec['q'] else []
    return (rec['task'], rec['pool'], round(rec['duration'], 3),
            tuple(round(x, 4) for x in (q0[:3] if q0 else [])),
            tuple(round(x, 4) for x in (qn[:3] if qn else [])),
            round(rec['E_mech'], 2))

_uniq = {}
for rec in lab_ablation:
    s = _sig(rec)
    if s in _uniq:
        # merge model + kind tags
        prev = _uniq[s]
        prev['models_selecting'] = sorted(set(
            prev.get('models_selecting', [prev.get('model','?')]) +
            [rec.get('model','?')]))
        prev['kinds_selecting'] = sorted(set(
            prev.get('kinds_selecting', [prev.get('kind','?')]) +
            [rec.get('kind','?')]))
    else:
        rec['models_selecting'] = [rec.get('model','?')]
        rec['kinds_selecting']  = [rec.get('kind','?')]
        _uniq[s] = rec
lab_ablation_dedup = list(_uniq.values())
print(f"\n  dedup: {len(lab_ablation)} picks -> "
      f"{len(lab_ablation_dedup)} unique trajectories to execute")

json.dump({'seed': SEED, 'n_tasks': len(TASK_REGIONS),
           'n_per_task': N_PER_TASK, 'n_deep': N_DEEP,
           'design': 'three-model ablation: greedy/white/full',
           'fixed_models': ['white', 'full'],
           'free_models': ['greedy', 'white', 'full'],
           'n_trajectories': len(lab_ablation_dedup),
           'trajectories': lab_ablation_dedup},
          open(f"{OUT_DIR}/lab_trajectories_ABLATION_V3.json", 'w'), indent=2)
pd.DataFrame(summary_rows).to_csv(f"{OUT_DIR}/tasks_summary_ABLATION_V3.csv", index=False)
pd.DataFrame(all_cand_rows).to_csv(f"{OUT_DIR}/candidates_all_ABLATION_V3.csv", index=False)
print(f"\nABLATION generation complete.")
print(f"  trajectories to execute: {len(lab_ablation_dedup)}")
print(f"  JSON : {OUT_DIR}/lab_trajectories_ABLATION_V3.json")
print(f"  CSVs : tasks_summary_ABLATION_V3.csv | candidates_all_ABLATION_V3.csv")
