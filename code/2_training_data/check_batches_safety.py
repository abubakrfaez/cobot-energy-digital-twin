"""
Screen the planned batches before they go to the robot.

Dissertation: Appendix E (screening at 1.25 rad/s and 5.0 rad/s^2).
Checks joint limits, velocity, acceleration, the safety box and singularity for
every trajectory written by generate_batches.py.

Speed and acceleration come from the time stamps. Until publication the script used
one time step for the whole motion, the median, and checked only new_F to new_J. With
that step the acceleration of short segments came out too low.

Reads: every plan in rerun/plans/
"""
import json, numpy as np
from pathlib import Path
import pinocchio as pin

PROJECT = str(Path(__file__).resolve().parents[2])
URDF    = f"{PROJECT}/models/gen3_2f85.urdf"

SAFE = {'x_min':-0.80,'x_max':1.00,'y_min':-0.50,
        'y_max':0.50,'z_min':0.20,'z_max':1.30}
JOINT_LIMITS = {2:(-2.41,2.41),4:(-2.66,2.66),6:(-2.23,2.23)}
JOINT_MARGIN = 0.15
MAX_VEL      = 1.25
MAX_ACCEL    = 5.0
SING_THRESH  = 0.02
CHECK_FRAMES = ['gen3_half_arm_2_link','gen3_forearm_link',
                'gen3_spherical_wrist_1_link','gen3_spherical_wrist_2_link',
                'gen3_bracelet_link','gen3_end_effector_link']

model = pin.buildModelFromUrdf(URDF)
mdata = model.createData()
arm_joint_ids=[model.getJointId(f'gen3_joint_{i}') for i in range(1,8)]
FRAME_IDS={n:model.getFrameId(n) for n in CHECK_FRAMES}
EE_ID=model.getFrameId('gen3_end_effector_link')

def build_q(a):
    q=pin.neutral(model)
    for k,jid in enumerate(arm_joint_ids):
        jm=model.joints[jid]; iq=jm.idx_q
        if jm.nq==2: q[iq],q[iq+1]=np.cos(a[k]),np.sin(a[k])
        else: q[iq]=a[k]
    return q

def pose_safe(a):
    q=build_q(a)
    pin.forwardKinematics(model,mdata,q)
    pin.updateFramePlacements(model,mdata)
    for fid in FRAME_IDS.values():
        p=mdata.oMf[fid].translation
        if not (SAFE['x_min']<=p[0]<=SAFE['x_max'] and
                SAFE['y_min']<=p[1]<=SAFE['y_max'] and
                SAFE['z_min']<=p[2]<=SAFE['z_max']):
            return False
    return True

def near_sing(a):
    q=build_q(a)
    pin.computeJointJacobians(model,mdata,q)
    pin.framesForwardKinematics(model,mdata,q)
    J=pin.getFrameJacobian(model,mdata,EE_ID,
                           pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    return np.linalg.svd(J[:,:7],compute_uv=False)[-1]<SING_THRESH

def check_traj(t,q):
    issues=[]
    if not np.all(np.diff(t)>0):
        return ['time stamps do not rise'],np.nan,np.nan,np.nan
    qd=np.gradient(q,t,axis=0)
    qdd=np.gradient(qd,t,axis=0)
    peak_v=float(np.max(np.abs(qd)))
    peak_a=float(np.max(np.abs(qdd)))
    # joint limits
    for jn,(lo,hi) in JOINT_LIMITS.items():
        c=jn-1
        if q[:,c].min()<lo+JOINT_MARGIN:
            issues.append(f'J{jn} too low')
        if q[:,c].max()>hi-JOINT_MARGIN:
            issues.append(f'J{jn} too high')
    # velocity
    if peak_v>MAX_VEL:
        issues.append(f'vel={peak_v:.3f}>{MAX_VEL}')
    # acceleration
    if peak_a>MAX_ACCEL:
        issues.append(f'accel={peak_a:.3f}>{MAX_ACCEL}')
    # safety box
    for k in range(0,len(q),5):
        if not pose_safe(q[k]):
            issues.append(f'box_violation@t={t[k]:.1f}s')
            break
    # singularity
    min_sv=np.inf
    for k in range(0,len(q),10):
        if near_sing(q[k]):
            issues.append(f'singularity@t={t[k]:.1f}s')
            break
        q_=build_q(q[k])
        pin.computeJointJacobians(model,mdata,q_)
        J=pin.getFrameJacobian(model,mdata,EE_ID,
                               pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        sv=np.linalg.svd(J[:,:7],compute_uv=False)[-1]
        min_sv=min(min_sv,sv)
    return issues, peak_v, peak_a, min_sv

# ── check all batches ─────────────────────────────────────────
PLANS = sorted(Path(PROJECT,'rerun/plans').glob('*.json'))
if not PLANS:
    raise SystemExit('No plans in rerun/plans. Run generate_batches.py first.')

print('='*65)
print('PRE-LAB SAFETY CHECK, all planned batches')
print('='*65)

total_safe=0; total_unsafe=0; all_results=[]

for fpath in PLANS:
    fname=fpath.name
    d=json.load(open(fpath))

    trajs=d['trajectories']
    n_safe=0; n_unsafe=0
    peak_vs=[]; peak_as=[]
    print(f"\n{fname} ({len(trajs)} trajectories):")

    for i,r in enumerate(trajs):
        t=np.array(r['t']); q=np.array(r['q'])
        issues,pv,pa,sv=check_traj(t,q)
        peak_vs.append(pv); peak_as.append(pa)
        if issues:
            n_unsafe+=1
            print(f"  #{i:2d} UNSAFE: {', '.join(issues)}")
        else:
            n_safe+=1

    total_safe+=n_safe; total_unsafe+=n_unsafe
    pv_arr=np.array(peak_vs); pa_arr=np.array(peak_as)
    status='ALL SAFE' if n_unsafe==0 else f'{n_unsafe} UNSAFE'
    print(f"  {status} | safe={n_safe}/{len(trajs)} | "
          f"peak_vel {pv_arr.mean():.3f}±{pv_arr.std():.3f} "
          f"[{pv_arr.min():.3f},{pv_arr.max():.3f}] | "
          f"peak_accel {pa_arr.mean():.2f}")
    all_results.append((fname,n_safe,n_unsafe,len(trajs),
                        pv_arr.mean(),pv_arr.max()))

print(f"\n{'='*65}")
print(f"OVERALL: {total_safe} SAFE | {total_unsafe} UNSAFE "
      f"out of {total_safe+total_unsafe} total")
if total_unsafe==0:
    print("All trajectories are safe")
else:
    print(f"{total_unsafe} trajectories will be skipped by record_batch.py")
print('='*65)
