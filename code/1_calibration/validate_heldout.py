"""
Validate the calibrated model on the held-out trajectory.

Dissertation: Figure 4 and the result 1.266 -> 0.530 N.m (58.2 %).

Loads the +/-20 % parameters (fitted on 29 trajectories) and compares the
uncalibrated CAD model and the calibrated model with the measured torques of
validation_traj, which was never used in the fit.

Reads : models/calibration/calib_pinocchio_20pct.json
        data/calibration/validation_traj.csv.xz (included in the repository)
Writes: results/figures/figure_04_calibration_validation.png
        results/tables/calibration_validation.json
"""
import json, os
from pathlib import Path
import numpy as np
import pinocchio as pin
from scipy.signal import butter, filtfilt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT  = str(Path(__file__).resolve().parents[2])
URDF     = f"{PROJECT}/models/gen3_2f85.urdf"
PARAMS   = f"{PROJECT}/models/calibration/calib_pinocchio_20pct.json"
VAL_CSV  = f"{PROJECT}/data/calibration/validation_traj.csv.xz"
FIGDIR   = f"{PROJECT}/results/figures"
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(f"{PROJECT}/results/tables", exist_ok=True)

SUBSAMPLE, TRIM_SEC, FILTER_ORDER, CUTOFF_HZ = 10, 2.0, 3, 5.0

ARM_LINKS = ['gen3_shoulder_link','gen3_half_arm_1_link','gen3_half_arm_2_link',
             'gen3_forearm_link','gen3_spherical_wrist_1_link',
             'gen3_spherical_wrist_2_link','gen3_bracelet_link']

# ---------- load model ----------
model = pin.buildModelFromUrdf(URDF)
data  = model.createData()
arm_joint_ids = [model.getJointId(f'gen3_joint_{i}') for i in range(1,8)]
arm_jids = [model.frames[model.getFrameId(l)].parentJoint for l in ARM_LINKS]

m_base = np.array([model.inertias[j].mass for j in arm_jids])
lever0 = [model.inertias[j].lever.copy() for j in arm_jids]
iner0  = [model.inertias[j].inertia.copy() for j in arm_jids]

cal = json.load(open(PARAMS))
m_cal = np.array(cal['arrays']['mass'])
Fv    = np.array(cal['arrays']['Fv'])
Fc    = np.array(cal['arrays']['Fc'])
print(f"Loaded params: {PARAMS}")
print(f"  Calibrated on {cal.get('n_calib_files','?')} trajectories | "
      f"ValRMSE(stored)={cal['rmse_validation']:.4f}")

def build_q(a):
    q = pin.neutral(model)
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

def set_masses(masses):
    for i,jid in enumerate(arm_jids):
        model.inertias[jid]=pin.Inertia(masses[i],lever0[i],iner0[i])

def predict(Qd,QDd,QDDd, masses, fv=None, fc=None):
    set_masses(masses)
    out=np.zeros((len(Qd),7))
    for n in range(len(Qd)):
        tf=pin.rnea(model,data,build_q(Qd[n]),build_v(QDd[n]),build_v(QDDd[n]))
        t=np.array([tf[model.joints[j].idx_v] for j in arm_joint_ids])
        if fv is not None:
            t += fv*QDd[n] + fc*np.sign(QDd[n])
        out[n]=t
    return out

# ---------- load validation trajectory ----------
raw=np.loadtxt(VAL_CSV,delimiter=',',skiprows=1)
t=raw[:,0]; q=raw[:,1:8]; qd=raw[:,8:15]; tau=raw[:,15:22]
dt=np.median(np.diff(t)); Fs=1/dt
Wn=min(max(CUTOFF_HZ/(Fs/2),1e-4),0.99)
b,a=butter(FILTER_ORDER,Wn,'low')
qd_f=filtfilt(b,a,qd,axis=0); tau_f=filtfilt(b,a,tau,axis=0)
qdd_f=filtfilt(b,a,np.gradient(qd_f,dt,axis=0),axis=0)
nT=int(round(TRIM_SEC/dt))
idx=np.arange(nT,len(t)-nT,SUBSAMPLE)
T=t[idx]-t[idx][0]
Q,QD,QDD,TAU = q[idx], qd_f[idx], qdd_f[idx], -tau_f[idx]   # SIGN FIX
print(f"Validation trajectory: {len(T)} points, {T[-1]:.1f}s")

# ---------- predictions ----------
tau_base = predict(Q,QD,QDD, m_base)                # CAD baseline (no friction)
tau_cal  = predict(Q,QD,QDD, m_cal, Fv, Fc)         # calibrated + friction

rmse_b = np.sqrt(np.mean((TAU-tau_base)**2))
rmse_c = np.sqrt(np.mean((TAU-tau_cal )**2))
imp    = 100*(rmse_b-rmse_c)/rmse_b
rj_b = np.sqrt(np.mean((TAU-tau_base)**2,axis=0))
rj_c = np.sqrt(np.mean((TAU-tau_cal )**2,axis=0))

print(f"\nOverall RMSE:  Baseline={rmse_b:.4f}  Calibrated={rmse_c:.4f}  ({imp:.1f}% better)")
for j in range(7):
    print(f"  Joint {j+1}: {rj_b[j]:.2f} -> {rj_c[j]:.2f}")

# ---------- figure ----------
fig,axes=plt.subplots(4,2,figsize=(16,18))
axes=axes.flatten()
for j in range(7):
    ax=axes[j]
    ax.plot(T,TAU[:,j],'k',lw=1.6,label='Measured')
    ax.plot(T,tau_base[:,j],'--',color='#D2691E',lw=1.3,label='Baseline (CAD)')
    ax.plot(T,tau_cal[:,j],color='#1f77b4',lw=1.3,label='Calibrated (Pinocchio)')
    ax.set_title(f'Joint {j+1}  (RMSE: {rj_b[j]:.2f} \u2192 {rj_c[j]:.2f})',
                 fontweight='bold',fontsize=13)
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Torque (N\u00b7m)')
    ax.grid(alpha=0.3)
    if j==0: ax.legend(fontsize=10,loc='upper right')
axes[7].axis('off')
fig.suptitle('Pinocchio \u00b120% Validation on Unseen Trajectory\n'
             f'Baseline {rmse_b:.3f} \u2192 Calibrated {rmse_c:.3f} N\u00b7m '
             f'({imp:.1f}% better)  |  29-trajectory calibration set',
             fontsize=15,fontweight='bold')
fig.tight_layout(rect=[0,0,1,0.955])

out=f"{FIGDIR}/figure_04_calibration_validation.png"
fig.savefig(out,dpi=300,bbox_inches='tight',facecolor='white')
print(f"\nSaved: {out}")

json.dump({'rmse_baseline':float(rmse_b),'rmse_calibrated':float(rmse_c),
           'improvement_pct':float(imp),
           'per_joint_baseline':rj_b.tolist(),
           'per_joint_calibrated':rj_c.tolist()},
          open(f"{PROJECT}/results/tables/calibration_validation.json",'w'),indent=2)
print(f"Saved metrics: results/tables/calibration_validation.json")
