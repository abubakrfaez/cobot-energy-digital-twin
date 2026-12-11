"""
Calibrate the white-box model in Pinocchio at four mass bounds.

Dissertation: Section 3.4 (Phase 1). The +/-20 % run gives the parameters used
everywhere else in this repository.

The fit is a nonlinear least-squares problem over 21 parameters: 7 link masses
and 14 friction coefficients (viscous and Coulomb for each joint). Centres of
mass and inertia tensors stay at their URDF values. It is solved four times,
with mass bounds of +/-10, 15, 20 and 30 %.

Calibration set: exactly 29 Fourier excitation trajectories
  - 20 slow   (calib_traj_1..20)
  -  7 medium (medium_traj_1..7)
  -  2 fast   (fast_traj_1..2)
validation_traj is held out and never enters the fit.

Reads : data/calibration/*.csv.xz (raw recordings, see data/README.md)
Writes: rerun/calibration/calib_pinocchio_{10,15,20,30}pct.json and
        calib_comparison.json
Time  : about 35 minutes per bound on the workstation used. check_calibration.py
        confirms the result in a few seconds.

The "baseline" printed here is the start of the fit: CAD masses with a first guess for
friction. The uncalibrated model of the dissertation (1.266 N.m) has no friction and is
computed in validate_heldout.py.
"""
import json, time, os
from pathlib import Path
import numpy as np
import pinocchio as pin
from scipy.signal import butter, filtfilt
from scipy.optimize import least_squares

# ============================================================
PROJECT   = str(Path(__file__).resolve().parents[2])
URDF      = f"{PROJECT}/models/gen3_2f85.urdf"
DATA_DIR  = f"{PROJECT}/data/calibration"
OUT_DIR   = f"{PROJECT}/rerun/calibration"   # the published parameters stay untouched

SUBSAMPLE    = 10
TRIM_SEC     = 2.0
FILTER_ORDER = 3
CUTOFF_HZ    = 5.0
BOUND_LEVELS = [0.10, 0.15, 0.20, 0.30]   # the four mass-bound runs

ARM_LINKS = ['gen3_shoulder_link','gen3_half_arm_1_link','gen3_half_arm_2_link',
             'gen3_forearm_link','gen3_spherical_wrist_1_link',
             'gen3_spherical_wrist_2_link','gen3_bracelet_link']

# ============================================================
# Explicit calibration file list: exactly 29 excitation trajectories.
# ============================================================
CALIB_FILES = (
    [f'calib_traj_{i}.csv.xz'  for i in range(1, 21)] +   # 20 slow
    [f'medium_traj_{i}.csv.xz' for i in range(1, 8)]  +   # 7 medium
    ['fast_traj_1.csv.xz', 'fast_traj_2.csv.xz']             # 2 fast
)

# ============================================================
print("Loading model...")
model = pin.buildModelFromUrdf(URDF)
data  = model.createData()
arm_joint_ids = [model.getJointId(f'gen3_joint_{i}') for i in range(1,8)]
arm_jids = [model.frames[model.getFrameId(l)].parentJoint for l in ARM_LINKS]

m_base=np.zeros(7); lever0=[]; inertia0=[]
for i, jid in enumerate(arm_jids):
    I = model.inertias[jid]
    m_base[i]=I.mass; lever0.append(I.lever.copy()); inertia0.append(I.inertia.copy())
print("Baseline masses:", np.round(m_base,4))
print("(Note: joint 7 includes gripper body - physically correct)")

# ---------- builders ----------
def build_q(a):
    q=pin.neutral(model)
    for k,jid in enumerate(arm_joint_ids):
        jm=model.joints[jid]; iq=jm.idx_q
        if jm.nq==2: q[iq],q[iq+1]=np.cos(a[k]),np.sin(a[k])
        else: q[iq]=a[k]
    return q
def build_v(vv):
    v=np.zeros(model.nv)
    for k,jid in enumerate(arm_joint_ids):
        v[model.joints[jid].idx_v]=vv[k]
    return v

# ---------- preprocess ----------
def preprocess_file(path):
    raw=np.loadtxt(path,delimiter=',',skiprows=1)
    if raw.shape[1]<22: return None
    t=raw[:,0]; q=raw[:,1:8]; qd=raw[:,8:15]; tau=raw[:,15:22]
    dt=np.median(np.diff(t))
    if dt<=0 or np.isnan(dt): return None
    Fs=1/dt; Wn=min(max(CUTOFF_HZ/(Fs/2),1e-4),0.99)
    b,a=butter(FILTER_ORDER,Wn,'low')
    qd_f=filtfilt(b,a,qd,axis=0); tau_f=filtfilt(b,a,tau,axis=0)
    qdd_f=filtfilt(b,a,np.gradient(qd_f,dt,axis=0),axis=0)
    nTrim=int(round(TRIM_SEC/dt))
    idx=np.arange(nTrim,len(t)-nTrim,SUBSAMPLE)
    return q[idx],qd_f[idx],qdd_f[idx],-tau_f[idx]   # SIGN FIX

print("\nLoading trajectories (explicit list, no wildcards)...")
files = [os.path.join(DATA_DIR, f) for f in CALIB_FILES]
missing = [f for f in files if not os.path.exists(f)]
assert not missing, (f"{len(missing)} calibration recordings are missing in data/calibration. "
                     "Download calibration_recordings_raw.tar, see data/README.md")
print(f"Calibration set: {len(files)} excitation trajectories "
      f"(20 slow + 7 medium + 2 fast)")

Q=[]; QD=[]; QDD=[]; TAU=[]
loaded, skipped = [], []
for f in files:
    r=preprocess_file(f)
    if r is None:
        skipped.append(os.path.basename(f)); continue
    loaded.append(os.path.basename(f))
    Q.append(r[0]); QD.append(r[1]); QDD.append(r[2]); TAU.append(r[3])
Q=np.vstack(Q); QD=np.vstack(QD); QDD=np.vstack(QDD); TAU=np.vstack(TAU)
N=Q.shape[0]
print(f"Loaded {len(loaded)}/{len(files)} files | Total points: {N} | Sign fix applied")
if skipped:
    print(f"WARNING - skipped (bad format): {skipped}")

# also load validation set separately (held-out, never in optimisation)
val=preprocess_file(os.path.join(DATA_DIR,'validation_traj.csv.xz'))
assert val is not None, "validation_traj.csv.xz is malformed"
Qv,QDv,QDDv,TAUv=val
Nv=Qv.shape[0]
print(f"Validation points: {Nv} (held-out trajectory)")

# ---------- model param application ----------
def apply_params(theta):
    masses=theta[:7]
    for i,jid in enumerate(arm_jids):
        model.inertias[jid]=pin.Inertia(masses[i],lever0[i],inertia0[i])

# ---------- residuals on a given dataset ----------
def residuals_on(theta, Qd,QDd,QDDd,TAUd):
    apply_params(theta)
    Fv=theta[7:14]; Fc=theta[14:21]
    M=Qd.shape[0]; err=np.zeros(M*7)
    for n in range(M):
        q=build_q(Qd[n]); v=build_v(QDd[n]); a_=build_v(QDDd[n])
        tf=pin.rnea(model,data,q,v,a_)
        trbd=np.array([tf[model.joints[jid].idx_v] for jid in arm_joint_ids])
        tfric=Fv*QDd[n]+Fc*np.sign(QDd[n])
        err[n*7:(n+1)*7]=TAUd[n]-(trbd+tfric)
    return err

def residuals_train(theta):
    return residuals_on(theta,Q,QD,QDD,TAU)

# ---------- initial guess ----------
theta0=np.concatenate([m_base,np.full(7,0.5),np.full(7,0.3)])
rmse_before=np.sqrt(np.mean(residuals_train(theta0)**2))
rmse_val_before=np.sqrt(np.mean(residuals_on(theta0,Qv,QDv,QDDv,TAUv)**2))
print(f"\nBaseline train RMSE: {rmse_before:.4f} | val RMSE: {rmse_val_before:.4f}\n")

# ============================================================
# RUN THE FOUR CALIBRATIONS      (cross_validate.py reuses everything above this line)
# ============================================================
os.makedirs(OUT_DIR, exist_ok=True)
all_results=[]
for tol in BOUND_LEVELS:
    print("="*66)
    print(f"  RUN: mass bounds +/-{int(tol*100)}%")
    print("="*66)
    lb=np.concatenate([(1-tol)*m_base,np.zeros(7),np.zeros(7)])
    ub=np.concatenate([(1+tol)*m_base,np.full(7,5.0),np.full(7,5.0)])

    t0=time.time()
    res=least_squares(residuals_train,theta0,bounds=(lb,ub),method='trf',
                      verbose=2,xtol=1e-8,ftol=1e-8,gtol=1e-8,max_nfev=200)
    el=time.time()-t0

    th=res.x
    rmse_tr=np.sqrt(np.mean(residuals_train(th)**2))
    rmse_v =np.sqrt(np.mean(residuals_on(th,Qv,QDv,QDDv,TAUv)**2))
    m_opt=th[:7]; Fv_opt=th[7:14]; Fc_opt=th[14:21]

    # check how many masses hit the bound
    hit=0
    for i in range(7):
        if abs(m_opt[i]-(1-tol)*m_base[i])<1e-3 or abs(m_opt[i]-(1+tol)*m_base[i])<1e-3:
            hit+=1

    # convergence status (important for max_nfev diagnosis)
    print(f"\n  +/-{int(tol*100)}% done in {el:.1f}s | "
          f"status={res.status} ({res.message})")
    print(f"  Train RMSE: {rmse_tr:.4f} | Validation RMSE: {rmse_v:.4f}")
    print(f"  Masses hitting bound: {hit}/7")
    print(f"  {'Joint':<6}{'M_base':>9}{'M_opt':>9}{'Change':>9}{'Fv':>8}{'Fc':>8}")
    for i in range(7):
        print(f"  {i+1:<6}{m_base[i]:>9.4f}{m_opt[i]:>9.4f}"
              f"{100*(m_opt[i]-m_base[i])/m_base[i]:>8.1f}%"
              f"{Fv_opt[i]:>8.3f}{Fc_opt[i]:>8.3f}")

    # save this run
    out={'bound_pct':int(tol*100),'rmse_train':float(rmse_tr),
         'rmse_validation':float(rmse_v),'masses_hit_bound':int(hit),
         'time_sec':float(el),'opt_status':int(res.status),
         'n_calib_files':len(loaded),
         'calib_files':loaded,
         'arrays':{'mass':m_opt.tolist(),'Fv':Fv_opt.tolist(),'Fc':Fc_opt.tolist()},
         'joints':[{'joint_id':i+1,'link_name':ARM_LINKS[i],
                    'mass':float(m_opt[i]),'Fv':float(Fv_opt[i]),'Fc':float(Fc_opt[i])}
                   for i in range(7)]}
    fname=f"{OUT_DIR}/calib_pinocchio_{int(tol*100)}pct.json"
    json.dump(out,open(fname,'w'),indent=2)
    print(f"  Saved: {fname}\n")
    all_results.append(out)

# ============================================================
# COMPARISON SUMMARY
# ============================================================
print("\n"+"#"*66)
print("                  COMPARISON SUMMARY")
print("#"*66)
print(f"Calibration set: {len(loaded)} excitation trajectories")
print(f"Baseline validation RMSE: {rmse_val_before:.4f} N·m")
print(f"{'Bounds':<10}{'TrainRMSE':>12}{'ValRMSE':>12}{'MassesAtBound':>16}")
print("-"*66)
for r in all_results:
    print(f"+/-{r['bound_pct']:<7}{r['rmse_train']:>12.4f}"
          f"{r['rmse_validation']:>12.4f}{r['masses_hit_bound']:>14}/7")
print("#"*66)
print("\nInterpretation guide:")
print(" - Lowest VALIDATION RMSE = best generalization")
print(" - Fewer masses at bound = more physical, less lumping")
print(" - Pick the bound that balances both.")

# save comparison
json.dump({'baseline_val_rmse':float(rmse_val_before),
           'n_calib_files':len(loaded),
           'calib_files':loaded,
           'runs':all_results},
          open(f"{OUT_DIR}/calib_comparison.json",'w'),indent=2)
print(f"\nSaved comparison: {OUT_DIR}/calib_comparison.json")
print("\nALL DONE.")
