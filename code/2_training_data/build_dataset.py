"""
Build the residual data set from the 325 raw training recordings.

Dissertation: Section 3.5 (Phase 2), Appendices E and F.
For each recording: take every 20th sample, filter, compute the calibrated joint
torques with RNEA and integrate. The target is
  Delta = (electrical energy - 32.6 W * time) - mechanical energy.
Output: 325 rows with 52 features each.

Not in the data set:
  - the 30 Fourier excitation recordings, which are reserved for the calibration
  - add_batch2_39, which hit a self-collision during execution

Note: the filter works with the median sample interval of each recording, and the
acceleration uses the recorded time stamps. The recordings are not interpolated to
a uniform time grid first (docs/PROVENANCE.md gives the effect, which is small).

Reads : data/training/*.csv.xz (raw recordings, see data/README.md)
        models/calibration/calib_pinocchio_20pct.json
Writes: rerun/dataset/training_dataset_full.csv. It is identical to the published
        data/processed/training_dataset_full.csv.
"""
import json, glob, os, csv, sys
from pathlib import Path
import numpy as np
import pinocchio as pin
from scipy.signal import butter, filtfilt
from collections import Counter

PROJECT  = str(Path(__file__).resolve().parents[2])
URDF     = f"{PROJECT}/models/gen3_2f85.urdf"
PARAMS   = f"{PROJECT}/models/calibration/calib_pinocchio_20pct.json"
DATA_DIR = f"{PROJECT}/data/training"
OUT_CSV  = f"{PROJECT}/rerun/dataset/training_dataset_full.csv"   # the published data set stays untouched
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

DOWNSAMPLE   = 20
FILTER_ORDER = 3
CUTOFF_HZ    = 5.0
TRIM_SEC     = 1.0
P_IDLE       = 32.6

EXCLUDE = (
    {f'calib_{i}'  for i in range(20)} |
    {f'medium_{i}' for i in range(7)}  |
    {'fast_0', 'fast_1'}               |
    {'add_batch2_39'}
)

ARM_LINKS = ['gen3_shoulder_link','gen3_half_arm_1_link','gen3_half_arm_2_link',
             'gen3_forearm_link','gen3_spherical_wrist_1_link',
             'gen3_spherical_wrist_2_link','gen3_bracelet_link']

print("Loading calibrated model...")
cal    = json.load(open(PARAMS))
masses = np.array(cal['arrays']['mass'])
Fv     = np.array(cal['arrays']['Fv'])
Fc     = np.array(cal['arrays']['Fc'])
print(f"Params file: {PARAMS}")
if 'n_calib_files' in cal:
    print(f"  (calibrated on {cal['n_calib_files']} excitation trajectories)")

model = pin.buildModelFromUrdf(URDF)
mdata = model.createData()
arm_joint_ids = [model.getJointId(f'gen3_joint_{i}') for i in range(1,8)]
arm_jids = [model.frames[model.getFrameId(l)].parentJoint for l in ARM_LINKS]

for i,jid in enumerate(arm_jids):
    old = model.inertias[jid]
    model.inertias[jid] = pin.Inertia(masses[i], old.lever, old.inertia)
print("Masses:", np.round(masses,4))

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

def tau_model(q_a, qd_a, qdd_a):
    q=build_q(q_a); v=build_v(qd_a); a=build_v(qdd_a)
    tf=pin.rnea(model,mdata,q,v,a)
    trbd=np.array([tf[model.joints[jid].idx_v] for jid in arm_joint_ids])
    return trbd + Fv*qd_a + Fc*np.sign(qd_a)

def col_pos(i): return 3+i*6+0
def col_vel(i): return 3+i*6+1

def process_file(path):
    raw = np.loadtxt(path, delimiter=',', skiprows=1)
    t=raw[:,0]; base_V=raw[:,1]; base_I=raw[:,2]
    q_meas  = np.column_stack([raw[:,col_pos(i)] for i in range(7)])
    qd_meas = np.column_stack([raw[:,col_vel(i)] for i in range(7)])

    idx=np.arange(0,len(t),DOWNSAMPLE)
    t=t[idx]; base_V=base_V[idx]; base_I=base_I[idx]
    q_meas=q_meas[idx]; qd_meas=qd_meas[idx]

    dt=np.median(np.diff(t)); Fs=1.0/dt
    Wn=min(max(CUTOFF_HZ/(Fs/2),1e-4),0.99)
    b,a=butter(FILTER_ORDER,Wn,'low')
    qd_f  = filtfilt(b,a,qd_meas,axis=0)
    q_f   = filtfilt(b,a,q_meas,axis=0)
    qdd_f = filtfilt(b,a,np.gradient(qd_f,t,axis=0),axis=0)

    nTrim=int(round(TRIM_SEC/dt))
    sl=slice(nTrim,len(t)-nTrim)
    t=t[sl]; base_V=base_V[sl]; base_I=base_I[sl]
    q_f=q_f[sl]; qd_f=qd_f[sl]; qdd_f=qdd_f[sl]
    N=len(t)

    P_elec=base_V*base_I
    E_total=np.trapezoid(P_elec-P_IDLE, t)

    tau_all=np.zeros((N,7))
    for n in range(N):
        tau_all[n]=tau_model(q_f[n],qd_f[n],qdd_f[n])
    P_mech=np.abs(tau_all*qd_f).sum(axis=1)
    E_mech=np.trapezoid(P_mech, t)
    Delta=E_total-E_mech

    feats={}; total_dist=0.0
    for j in range(7):
        absqd=np.abs(qd_f[:,j]); absqdd=np.abs(qdd_f[:,j])
        dist=np.trapezoid(absqd,t)
        work=np.trapezoid(np.abs(tau_all[:,j]*qd_f[:,j]),t)
        feats[f'j{j+1}_mean_qd']  = absqd.mean()
        feats[f'j{j+1}_max_qd']   = absqd.max()
        feats[f'j{j+1}_mean_qdd'] = absqdd.mean()
        feats[f'j{j+1}_max_qdd']  = absqdd.max()
        feats[f'j{j+1}_dist']     = dist
        feats[f'j{j+1}_mean_tau'] = np.abs(tau_all[:,j]).mean()
        feats[f'j{j+1}_work']     = work
        total_dist+=dist
    feats['duration']     = t[-1]-t[0]
    feats['E_mech_total'] = E_mech
    feats['total_dist']   = total_dist
    return feats, E_mech, E_total, Delta, N, dt

def get_files():
    patterns = [
        ('rand1',      'rand1_*.csv.xz'),
        ('rand2',      'rand2_*.csv.xz'),
        ('add_batch1', 'add_batch1_*.csv.xz'),
        ('add_batch2', 'add_batch2_*.csv.xz'),
        ('new_F',      'new_F_*.csv.xz'),
        ('new_H',      'new_H_*.csv.xz'),
        ('new_I',      'new_I_*.csv.xz'),
        ('new_J',      'new_J_*.csv.xz'),
    ]
    files=[]; excluded_found=[]
    for grp,pat in patterns:
        found=sorted(glob.glob(os.path.join(DATA_DIR,pat)),
                     key=lambda x: int(x.split('_')[-1].split('.')[0]))
        for f in found:
            name=os.path.basename(f).replace('.csv.xz','')
            if name in EXCLUDE:
                excluded_found.append(name)
            else:
                files.append((grp,name,f))
    return files, excluded_found

def main():
    files, excluded_found = get_files()
    if not files:
        sys.exit("No raw recordings in data/training. Download training_recordings_raw.tar, see data/README.md")
    print(f"\nTotal files to process: {len(files)}")
    print(f"Excluded (found on disk): {excluded_found if excluded_found else 'none'}")
    print(f"Excitation groups (calib/medium/fast): NOT loaded by design\n")

    counts=Counter(g for g,_,_ in files)
    for grp,n in sorted(counts.items()): print(f"  {grp}: {n}")
    print()

    rows=[]; feat_names=None; errors=[]

    for grp,name,path in files:
        try:
            feats,Em,Et,D,N,dt=process_file(path)
        except Exception as e:
            print(f"  ERROR {name}: {e}")
            errors.append(name); continue
        if feat_names is None: feat_names=list(feats.keys())
        rows.append({'trajectory':name,'group':grp,**feats,
                     'E_mech':Em,'E_total':Et,'Delta':D})
        print(f"  {name:20s} | {grp:10s} | E_mech={Em:7.1f} | "
              f"E_total={Et:7.1f} | Delta={D:7.1f} J")

    cols=['trajectory','group']+feat_names+['E_mech','E_total','Delta']
    with open(OUT_CSV,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols)
        w.writeheader()
        for r in rows: w.writerow(r)

    D_arr =np.array([r['Delta']    for r in rows])
    Em_arr=np.array([r['E_mech']   for r in rows])
    Et_arr=np.array([r['E_total']  for r in rows])
    dur   =np.array([r['duration'] for r in rows])

    print(f"\n{'='*60}")
    print(f"Saved: {OUT_CSV}")
    print(f"  {len(rows)} trajectories x {len(feat_names)} features")
    if errors: print(f"  ERRORS: {errors}")
    print(f"\nSummary (P_idle={P_IDLE}W removed):")
    print(f"  E_total: {Et_arr.min():.1f} - {Et_arr.max():.1f} J  (mean {Et_arr.mean():.1f})")
    print(f"  E_mech : {Em_arr.min():.1f} - {Em_arr.max():.1f} J  (mean {Em_arr.mean():.1f})")
    print(f"  Delta  : {D_arr.min():.1f} - {D_arr.max():.1f} J  (mean {D_arr.mean():.1f})")
    print(f"  Neg D  : {(D_arr<0).sum()} trajectories")

    print(f"\nPer group (batches of Appendix E):")
    for grp in ['rand1','rand2','add_batch1','add_batch2',
                'new_F','new_H','new_I','new_J']:
        gd=np.array([r['Delta'] for r in rows if r['group']==grp])
        if len(gd):
            print(f"  {grp:12s}: {len(gd):3d} trajs | "
                  f"D {gd.min():.1f} - {gd.max():.1f} (mean {gd.mean():.1f})")

    r_net = np.corrcoef(D_arr, dur)[0,1]
    r_raw = np.corrcoef(D_arr + P_IDLE*dur, dur)[0,1]
    print(f"\nIdle subtraction (Section 3.5):")
    print(f"  r(Delta_raw, duration) = {r_raw:.3f}   (dissertation: 0.998)")
    print(f"  r(Delta_net, duration) = {r_net:.3f}   (dissertation: 0.758)")

    weak=[r['trajectory'] for r in rows if r['Delta']<2.0]
    print(f"  Delta<2J (filtered later in training): {len(weak)} -> {weak}")
    print('='*60)

if __name__=='__main__':
    main()
