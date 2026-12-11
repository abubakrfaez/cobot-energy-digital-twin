"""
Run the hardware session: execute and record the 60 selected trajectories.

Dissertation: Section 3.3, Section 4.1, Appendices B and C.2.

  - The predictions of all three models are written to a manifest before any motion.
  - Every trajectory passes the gates before it may run: G1 joint limits,
    G2 velocity and acceleration, G3 safety box, G4 singularity, G6 time base.
    G5 checks that the arm is at q_start before each trajectory.
  - The operator confirms every trajectory.
  - The arm returns by playing the same path backwards. It never homes on its own.

Motion commands go through ROS2 (/joint_trajectory_controller). The log is read
from the Kortex BaseCyclic interface over UDP port 10001 (45 columns).

Usage : python code/4_generate_and_select/run_lab_session.py --dry       gates only, no robot
        python code/4_generate_and_select/run_lab_session.py             full session
        python code/4_generate_and_select/run_lab_session.py --start N   resume at number N
Robot : set KINOVA_IP, KINOVA_USER, KINOVA_PASSWORD if they differ from the
        factory defaults
Reads : data/candidates/lab_trajectories_ABLATION_V3.json
Writes: rerun/recordings/ablation_session/<name>_ABL_<pool>.csv and
        ablation_predictions_manifest.csv

KNOWN PROBLEM: the output name has no rank index. T11 candidates that share a name
overwrite each other, and 19 of the 29 T11 recordings of the session were lost this
way (Appendix L). The code is kept as it ran. Add the rank to the name before you
use it for a new session (see the comment at the line that builds fname).

SAFETY: this script moves a real arm. A person must watch it with a hand on the
emergency stop.
"""
import collections, collections.abc
for _n in ['MutableMapping','MutableSequence','Iterable','Mapping','Sequence']:
    setattr(collections, _n, getattr(collections.abc, _n))

import time, json, csv, os, sys, threading
from pathlib import Path
import numpy as np
import pinocchio as pin

DRY = ('--dry' in sys.argv)
START_IDX = 0
if '--start' in sys.argv:
    START_IDX = int(sys.argv[sys.argv.index('--start')+1]) - 1  # 1-indexed

if not DRY:
    import rclpy
    from rclpy.node import Node
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from builtin_interfaces.msg import Duration
    import kortex_api.autogen.client_stubs.BaseCyclicClientRpc as BaseCyclicRpc
    from kortex_api.UDPTransport import UDPTransport
    from kortex_api.RouterClient import RouterClient
    from kortex_api.SessionManager import SessionManager
    from kortex_api.autogen.messages import Session_pb2

ROBOT_IP = os.environ.get("KINOVA_IP", "192.168.1.10")   # factory default address
PROJECT  = str(Path(__file__).resolve().parents[2])
URDF     = f"{PROJECT}/models/gen3_2f85.urdf"
# (input file is ABLATION_J, defined below with load_session)
OUT_DIR  = f"{PROJECT}/rerun/recordings/ablation_session"   # published recordings are never overwritten
os.makedirs(OUT_DIR, exist_ok=True)

Q_START = np.array([-0.0, 0.261, 3.14, -2.27, 0.0, 0.96, 1.57])
JOINT_LIMITS = {2:(-2.41,2.41), 4:(-2.66,2.66), 6:(-2.23,2.23)}
JOINT_MARGIN = 0.15
MAX_VEL, MAX_ACC = 1.2, 4.0
SAFE = {'x_min':-0.80,'x_max':1.00,'y_min':-0.50,'y_max':0.50,
        'z_min':0.20,'z_max':1.30}
SING_THR = 0.02
CHECK_FRAMES = ['gen3_half_arm_2_link','gen3_forearm_link',
                'gen3_spherical_wrist_1_link','gen3_spherical_wrist_2_link',
                'gen3_bracelet_link','gen3_end_effector_link']
HOMING_TIME, SETTLE_TIME, HOME_TOL = 15.0, 1.0, 0.05
# HOMING_TIME and Commander.home() come from an earlier runner. This runner never
# calls them: the arm returns to Q_START by reverse playback of the checked path.

model = pin.buildModelFromUrdf(URDF)
pdata = model.createData()
arm_joint_ids=[model.getJointId(f'gen3_joint_{i}') for i in range(1,8)]
FRAME_IDS={n:model.getFrameId(n) for n in CHECK_FRAMES}
EE_ID=model.getFrameId('gen3_end_effector_link')

def make_q(a):
    q=pin.neutral(model)
    for k,jid in enumerate(arm_joint_ids):
        jm=model.joints[jid]; iq=jm.idx_q
        if jm.nq==2: q[iq],q[iq+1]=np.cos(a[k]),np.sin(a[k])
        else: q[iq]=a[k]
    return q

def pose_safe(a):
    q=make_q(a)
    pin.forwardKinematics(model,pdata,q); pin.updateFramePlacements(model,pdata)
    for fid in FRAME_IDS.values():
        p=pdata.oMf[fid].translation
        if not (SAFE['x_min']<=p[0]<=SAFE['x_max'] and
                SAFE['y_min']<=p[1]<=SAFE['y_max'] and
                SAFE['z_min']<=p[2]<=SAFE['z_max']): return False
    return True

def near_sing(a):
    q=make_q(a)
    pin.computeJointJacobians(model,pdata,q)
    pin.framesForwardKinematics(model,pdata,q)
    J=pin.getFrameJacobian(model,pdata,EE_ID,pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    return np.linalg.svd(J[:,:7],compute_uv=False)[-1]<SING_THR

def clean_dups(t,q):
    t=np.asarray(t,float); q=np.asarray(q,float)
    d=np.diff(t)
    if np.any(d<0): return None,None
    keep=np.concatenate(([True],d>1e-9))
    return t[keep],q[keep]

def gate_check(t,q):
    if q.ndim!=2 or q.shape[1]!=7: return False,"G0 shape"
    if not np.all(np.diff(t)>0):   return False,"G6 time"
    dur=t[-1]-t[0]
    if not (0.5<dur<60):           return False,f"G6 dur {dur:.1f}"
    for jn,(lo,hi) in JOINT_LIMITS.items():
        c=jn-1
        if q[:,c].min()<lo+JOINT_MARGIN or q[:,c].max()>hi-JOINT_MARGIN:
            return False,f"G1 j{jn}"
    qd=np.gradient(q,t,axis=0); qdd=np.gradient(qd,t,axis=0)
    if not (np.all(np.isfinite(qd)) and np.all(np.isfinite(qdd))):
        return False,"G2 NaN"
    if np.max(np.abs(qd))>MAX_VEL:  return False,f"G2 vel {np.max(np.abs(qd)):.2f}"
    if np.max(np.abs(qdd))>MAX_ACC: return False,f"G2 acc {np.max(np.abs(qdd)):.2f}"
    for k in range(0,len(q),5):
        if not pose_safe(q[k]): return False,f"G3 box@{k}"
    for k in range(0,len(q),10):
        if near_sing(q[k]): return False,f"G4 sing@{k}"
    return True,"OK"

# ---------- Kortex logger (same class as in record_batch.py) ----------
class Kortex:
    def __init__(self):
        self.tr=UDPTransport(); self.tr.connect(ROBOT_IP,10001)
        self.r=RouterClient(self.tr,lambda e:print(e))
        si=Session_pb2.CreateSessionInfo()
        si.username=os.environ.get('KINOVA_USER','admin'); si.password=os.environ.get('KINOVA_PASSWORD','admin')  # factory defaults
        self.sm=SessionManager(self.r); self.sm.CreateSession(si)
        self.bc=BaseCyclicRpc.BaseCyclicClient(self.r)
        self.recording=False; self.rows=[]; self.t0=None; self._stop=False
    def angles_rad(self):
        fb=self.bc.RefreshFeedback(); out=[]
        for i in range(7):
            rad=np.deg2rad(fb.actuators[i].position)
            out.append(np.arctan2(np.sin(rad),np.cos(rad)))
        return np.array(out)
    def snapshot(self):
        fb=self.bc.RefreshFeedback(); t=time.time()-self.t0
        row=[round(t,5),round(fb.base.arm_voltage,4),round(fb.base.arm_current,4)]
        for i in range(7):
            ac=fb.actuators[i]
            rad=np.arctan2(np.sin(np.deg2rad(ac.position)),np.cos(np.deg2rad(ac.position)))
            row+=[round(rad,6),round(np.deg2rad(ac.velocity),6),round(ac.torque,5),
                  round(ac.current_motor,5),round(ac.voltage,4),round(ac.temperature_motor,3)]
        return row
    def loop(self):
        while not self._stop:
            if self.recording:
                try: self.rows.append(self.snapshot())
                except Exception as e: print("read err:",e)
            else: time.sleep(0.001)
    def start(self): self.rows=[]; self.t0=time.time(); self.recording=True
    def stop(self): self.recording=False
    def shutdown(self):
        self._stop=True; time.sleep(0.2)
        try: self.sm.CloseSession(); self.tr.disconnect()
        except: pass

def header():
    h=['t','base_voltage','base_current']
    for i in range(1,8): h+=[f'pos{i}',f'vel{i}',f'tau{i}',f'cur{i}',f'volt{i}',f'temp{i}']
    return h

if not DRY:
    class Commander(Node):
        def __init__(self):
            super().__init__('lab_session_v3')
            self.order=[f'joint_{i}' for i in range(1,8)]
            self.pub=self.create_publisher(JointTrajectory,
                     '/joint_trajectory_controller/joint_trajectory',10)
        def send(self,t_arr,q_traj):
            traj=JointTrajectory(); traj.joint_names=self.order
            step=1 # FULL RESOLUTION FOR STRICT 3.0s TIMING
            idxs=list(range(0,len(t_arr),step))
            if idxs[-1]!=len(t_arr)-1: idxs.append(len(t_arr)-1)
            for k in idxs:
                pt=JointTrajectoryPoint(); pt.positions=list(q_traj[k])
                s=int(t_arr[k])
                pt.time_from_start=Duration(sec=s,nanosec=int((t_arr[k]-s)*1e9))
                traj.points.append(pt)
            self.pub.publish(traj)
        def home(self,q_start,dur):
            traj=JointTrajectory(); traj.joint_names=self.order
            pt=JointTrajectoryPoint(); pt.positions=list(q_start)
            pt.time_from_start=Duration(sec=int(dur),nanosec=0)
            traj.points.append(pt); self.pub.publish(traj)

ABLATION_J = f"{PROJECT}/data/candidates/lab_trajectories_ABLATION_V3.json"

def load_session():
    """Load the three-model ablation trajectories (already deduplicated in the
    generator). Each record carries models_selecting + kinds_selecting so we
    know which model(s) picked it. Safety is unchanged: every trajectory still
    passes gate_check before motion, and returns are reverse-playback."""
    data = json.load(open(ABLATION_J))
    trajs = data['trajectories']
    S = []
    for tr in trajs:
        task = tr['task'].split('_')[0]
        pool = tr['pool']
        models = '+'.join(tr.get('models_selecting', [tr.get('model','?')]))
        kinds  = '+'.join(tr.get('kinds_selecting',  [tr.get('kind','?')]))
        name = f"{task}_{pool}_{models}_{kinds}"
        t, q = clean_dups(tr['t'], tr['q'])
        if t is None:
            print(f"  LOAD-REJECT {name}"); continue
        # prediction = the FULL grey-box value stored (E_total_pred); we also
        # keep the white-box and greedy scores for per-model accuracy later.
        S.append({'name': name, 'suffix': f'_ABL_{pool}', 't': t, 'q': q,
                  'kind': kinds, 'pool': pool,
                  'pred': tr.get('E_total_pred', float('nan')),
                  'pred_white': tr.get('score_white', float('nan')),
                  'pred_greedy': tr.get('score_greedy', float('nan')),
                  'pred_full': tr.get('score_full', float('nan')),
                  'models': models,
                  'dur': float(t[-1]-t[0]),
                  'emech': tr.get('E_mech', float('nan'))})
    # order: fixed first, then free; within, by task
    S.sort(key=lambda x: (0 if x['pool']=='fixed' else 1,
                          x['name'].split('_')[0]))
    print(f"\nTHREE-MODEL ABLATION SESSION")
    print(f"Loaded {len(S)} unique trajectories from lab_trajectories_ABLATION_V3.json")
    nf = sum(1 for s in S if s['pool']=='fixed')
    print(f"  {nf} FIXED (white/full)  +  {len(S)-nf} FREE (greedy/white/full)")
    for i, s in enumerate(S, 1):
        print(f"  {i:2}. {s['name']:<28} [{s['models']}] "
              f"E_mech={s['emech']:6.1f} pred={s['pred']:.1f} dur={s['dur']:.2f}")
    return S

def main():
    session=load_session()

    import csv as _csv
    os.makedirs(OUT_DIR, exist_ok=True)
    _man = f"{OUT_DIR}/ablation_predictions_manifest.csv"
    with open(_man, 'w', newline='') as _f:
        _w = _csv.writer(_f)
        _w.writerow(['name','pool','models_selecting','pred_full_J',
                     'pred_white_J','pred_greedy_J','duration_s'])
        for _s in session:
            _w.writerow([_s['name'], _s['pool'], _s['models'],
                         f"{_s['pred']:.4f}", f"{_s['pred_white']:.4f}",
                         f"{_s['pred_greedy']:.4f}", f"{_s['dur']:.4f}"])
    print(f"predictions (all 3 models) committed BEFORE measurement -> {_man}")
    print(f"\n{'='*60}\nLAB SESSION: {len(session)} trajectories "
          f"{'[DRY]' if DRY else ''}\n{'='*60}")

    # pre-check all gates
    print("\nPre-checking all gates...")
    flags=[]
    for s in session:
        ok,r=gate_check(s['t'],s['q'])
        flags.append(ok)
        print(f"  {s['name']:<22} {'OK' if ok else 'FAIL: '+r}")
    n_ok=sum(flags)
    print(f"\n{n_ok}/{len(session)} pass gates.")
    if DRY or n_ok==0:
        print("Dry run complete." if DRY else "Nothing to run."); return

    print("\nConnecting Kortex (UDP:10001)...")
    kx=Kortex(); th=threading.Thread(target=kx.loop,daemon=True); th.start()
    rclpy.init(); cmd=Commander(); time.sleep(0.5)

    print("\n"+"="*60)
    print("Terminal 1 must be running robot.launch.py (ROS2).")
    print("SESSION: three-model ablation (FIXED white/full, FREE greedy/white/full)")
    print("Keep hand near E-STOP the entire session.")
    print("idle recordings: run record_idle.py separately (open/mid/close).")
    print("*** CRITICAL: manually jog the robot to Q_START BEFORE starting.")
    print("    The FIRST move assumes the robot is already at/near Q_START.")
    print("    After each task, RETURN is reverse-playback of the safe task")
    print("    path (safe by construction). Every task starts from Q_START.")
    print("="*60)
    # verify robot is at Q_START before starting — else abort
    cur0=kx.angles_rad(); e0=np.abs(cur0-Q_START); e0=np.minimum(e0,2*np.pi-e0)
    print(f"Current distance from Q_START: {e0.max():.3f} rad")
    if e0.max()>0.30:
        print(f"*** ROBOT NOT AT Q_START ({e0.max():.3f} rad > 0.30). "
              f"Jog it to Q_START manually first, then restart. ABORTING.")
        return
    input("ENTER to start the session (robot confirmed near Q_START)...")

    results=[]
    for i,s in enumerate(session):
        if i < START_IDX:
            continue  # skip (--start): already recorded
        if not flags[i]:
            results.append((s['name'],'GATE-SKIP')); continue
        ta,qa=s['t'],s['q']
        print(f"\n[{i+1}/{len(session)}] {s['name']}{s['suffix']}  "
              f"pred={s['pred']:.1f}J  dur={s['dur']:.1f}s")
        c=input("  ENTER=run | s=skip | q=quit : ").strip().lower()
        if c=='q': break
        if c=='s': results.append((s['name'],'SKIP-user')); continue

        # G5: robot must be at Q_START now (reverse playback always returns it).
        # if not (unexpected failure), do NOT attempt blind homing (an
        # unchecked path could dip) — stop for safe manual intervention.
        cur=kx.angles_rad(); err=np.abs(cur-Q_START); err=np.minimum(err,2*np.pi-err)
        if err.max()>HOME_TOL:
            print(f"  *** NOT AT Q_START ({err.max():.3f} rad). Reverse return "
                  f"may have failed. STOPPING for a manual check, do NOT auto-home.")
            results.append((s['name'],'NOT-AT-QSTART')); break
        time.sleep(SETTLE_TIME)

        # execute + record (task = Q_START -> task waypoints, fully measured)
        kx.start(); cmd.send(ta,qa)
        print(f"  executing+recording {s['dur']:.0f}s...")
        deadline=time.time()+s['dur']+2.0
        while time.time()<deadline: rclpy.spin_once(cmd,timeout_sec=0.01)
        kx.stop()

        # return = reverse playback of the task path.
        # qa is checked at every sample, so its reverse is safe by
        # construction: every return point is a checked forward point.
        # unmeasured (no kx.start); timing preserves the safe forward profile.
        print(f"  reverse playback to Q_START (safe by construction)...")
        qa_rev = qa[::-1].copy()               # task waypoints reversed
        # reverse the original time itself (not a constant dt): preserves
        # the safe forward velocity profile (same intervals, reversed order)
        ta_rev = (ta[-1] - ta[::-1]).copy()
        cmd.send(ta_rev, qa_rev)
        deadline=time.time()+float(ta_rev[-1])+2.0
        while time.time()<deadline: rclpy.spin_once(cmd,timeout_sec=0.01)

        rows=np.array(kx.rows)
        # The name has no rank index, so T11 candidates selected by the same models
        # overwrite each other (Appendix L). For a new session add the rank, for
        # example f"{s['name']}_r{rank}".
        fname=f"{OUT_DIR}/{s['name']}{s['suffix']}.csv"
        with open(fname,'w',newline='') as f:
            w=csv.writer(f); w.writerow(header()); w.writerows(kx.rows)

        if len(rows)<10:
            print("  NO DATA, stopping."); results.append((s['name'],'NODATA')); break
        moved=rows[:,3].max()-rows[:,3].min()
        vmin=rows[:,1].min()
        print(f"  saved {s['name']}{s['suffix']}.csv | {len(rows)} pts | "
              f"moved {moved:.3f} rad | Vmin {vmin:.1f}V")
        if moved<0.05 and False:   # switched off for this session: it looks at joint 1 only
            print("  ROBOT DID NOT MOVE, stopping."); results.append((s['name'],'STALL')); break
        if vmin<18.0:
            print("  VOLTAGE DROP, stopping."); results.append((s['name'],'VDROP')); break
        results.append((s['name'],'DONE'))

    # no blind final homing: robot is at Q_START from the last reverse return.
    cur=kx.angles_rad(); err=np.abs(cur-Q_START); err=np.minimum(err,2*np.pi-err)
    print(f"\nFinal position: {err.max():.3f} rad from Q_START "
          f"({'at Q_START' if err.max()<HOME_TOL else 'CHECK MANUALLY'})")

    print(f"\n{'='*60}\nSESSION SUMMARY\n{'-'*60}")
    for n,st in results: print(f"  {n:<22} {st}")
    print(f"{'-'*60}\nDone: {sum(1 for _,s in results if s=='DONE')}/{len(session)}")
    print(f"Files: {OUT_DIR}/")
    print("BACKUP: USB + cloud before leaving!")
    kx.shutdown(); cmd.destroy_node(); rclpy.shutdown()

if __name__=='__main__':
    main()
