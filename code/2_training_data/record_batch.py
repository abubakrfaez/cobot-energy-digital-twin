"""
Execute and record all trajectories of one planned batch on the robot.

Dissertation: Section 3.5 (Phase 2), Appendix B (45 logged columns).
One confirmation at the start, then the batch runs without further input:
  - every trajectory passes a safety check, unsafe ones are skipped
  - the arm returns to q_start between trajectories
  - the batch stops if the arm does not move, the voltage drops or homing fails

Motion commands go through ROS2 (/joint_trajectory_controller). The log is read
from the Kortex BaseCyclic interface over UDP port 10001.

Usage : python code/2_training_data/record_batch.py <plan.json> <prefix> [first index]
Robot : set KINOVA_IP, KINOVA_USER, KINOVA_PASSWORD if they differ from the
        factory defaults
Writes: rerun/recordings/training/<prefix>_<i>.csv

The limits are those of generate_batches.py and the same for every batch, with a floor
of 0.20 m. rand1 was recorded with an earlier floor of 0.15 m.
Two checks were added for publication: time stamps that rise, and the acceleration.

SAFETY: this runner moves a real arm, and it returns home with a direct motion that
the controller plans itself. A person must watch it with a hand on the emergency
stop. The later runner in code/4_generate_and_select replaced this return motion
with reverse playback.
"""
import collections, collections.abc
for _n in ['MutableMapping','MutableSequence','Iterable','Mapping','Sequence']:
    setattr(collections, _n, getattr(collections.abc, _n))

import time, json, csv, os, sys, threading
from pathlib import Path
import numpy as np
import pinocchio as pin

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
OUT_DIR  = f"{PROJECT}/rerun/recordings/training"   # published recordings are never overwritten

SAFE = {'x_min':-0.80,'x_max':1.00,'y_min':-0.50,'y_max':0.50,'z_min':0.20,'z_max':1.30}
JOINT_LIMITS = {2:(-2.41,2.41), 4:(-2.66,2.66), 6:(-2.23,2.23)}
JOINT_MARGIN = 0.15
CHECK_FRAMES = ['gen3_half_arm_2_link','gen3_forearm_link','gen3_spherical_wrist_1_link',
                'gen3_spherical_wrist_2_link','gen3_bracelet_link','gen3_end_effector_link']
MAX_JOINT_VEL = 1.2
MAX_JOINT_ACC = 4.0
SINGULARITY_THRESHOLD = 0.02
HOMING_TIME = 6.0
SETTLE_TIME = 1.0
HOME_TOL_RAD = 0.05
BETWEEN_DELAY = 1.0

model = pin.buildModelFromUrdf(URDF)
pdata = model.createData()
FRAME_IDS = {n: model.getFrameId(n) for n in CHECK_FRAMES}
EE_ID = model.getFrameId('gen3_end_effector_link')
arm_joint_ids = [model.getJointId(f'gen3_joint_{i}') for i in range(1,8)]

def make_q(a):
    q = pin.neutral(model)
    for k,jid in enumerate(arm_joint_ids):
        jm = model.joints[jid]; iq = jm.idx_q
        if jm.nq==2: q[iq],q[iq+1]=np.cos(a[k]),np.sin(a[k])
        else: q[iq]=a[k]
    return q

def pose_safe(a):
    q=make_q(a)
    pin.forwardKinematics(model,pdata,q); pin.updateFramePlacements(model,pdata)
    for fid in FRAME_IDS.values():
        p=pdata.oMf[fid].translation
        if not (SAFE['x_min']<=p[0]<=SAFE['x_max'] and SAFE['y_min']<=p[1]<=SAFE['y_max']
                and SAFE['z_min']<=p[2]<=SAFE['z_max']):
            return False
    return True

def near_sing(a):
    q=make_q(a)
    pin.computeJointJacobians(model,pdata,q); pin.framesForwardKinematics(model,pdata,q)
    J=pin.getFrameJacobian(model,pdata,EE_ID,pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    return np.linalg.svd(J[:,:7],compute_uv=False)[-1] < SINGULARITY_THRESHOLD

def check_traj(t_arr,q_traj):
    # added for publication: with a repeated time stamp the speed below is not a number,
    # and the speed check let the motion pass
    if not np.all(np.diff(t_arr)>0): return False,"time"

    for jn,(lo,hi) in JOINT_LIMITS.items():
        c=jn-1
        if q_traj[:,c].min()<lo+JOINT_MARGIN or q_traj[:,c].max()>hi-JOINT_MARGIN:
            return False,f"joint{jn}limit"

    for k in range(len(q_traj)):
        if not pose_safe(q_traj[k]): return False,f"box@{k}"

    qd = np.gradient(q_traj, t_arr, axis=0)

    if np.max(np.abs(qd)) > (MAX_JOINT_VEL + 0.01):
        return False,"vel"

    # added for publication
    if np.max(np.abs(np.gradient(qd, t_arr, axis=0))) > MAX_JOINT_ACC + 0.01:
        return False,"acc"

    for k in range(0,len(q_traj),10):
        if near_sing(q_traj[k]): return False,f"sing@{k}"

    return True,"OK"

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

class Commander(Node):
    def __init__(self):
        super().__init__('batch_runner')
        self.order=[f'joint_{i}' for i in range(1,8)]
        self.pub=self.create_publisher(JointTrajectory,
                 '/joint_trajectory_controller/joint_trajectory',10)
    def send(self,t_arr,q_traj):
        traj=JointTrajectory(); traj.joint_names=self.order
        # send waypoints every ~50 points to avoid overwhelming controller
        step=max(1,len(t_arr)//20)
        indices=list(range(0,len(t_arr),step))
        if indices[-1]!=len(t_arr)-1: indices.append(len(t_arr)-1)
        for k in indices:
            pt=JointTrajectoryPoint(); pt.positions=list(q_traj[k])
            s=int(t_arr[k]); pt.time_from_start=Duration(sec=s,nanosec=int((t_arr[k]-s)*1e9))
            traj.points.append(pt)
        self.pub.publish(traj)
    def home(self,q_start,dur):
        traj=JointTrajectory(); traj.joint_names=self.order
        pt=JointTrajectoryPoint(); pt.positions=list(q_start)
        pt.time_from_start=Duration(sec=int(dur),nanosec=0)
        traj.points.append(pt); self.pub.publish(traj)

def header():
    h=['t','base_voltage','base_current']
    for i in range(1,8): h+=[f'pos{i}',f'vel{i}',f'tau{i}',f'cur{i}',f'volt{i}',f'temp{i}']
    return h

def main():
    if len(sys.argv)<3:
        print("Usage: python record_batch.py <plan.json> <prefix> [first index]")
        print("  e.g. python code/2_training_data/record_batch.py rerun/plans/add_batch1.json add_batch1")
        return
    json_path=sys.argv[1]; prefix=sys.argv[2]
    start_idx=int(sys.argv[3]) if len(sys.argv)>3 else 0
    d=json.load(open(json_path))
    key='calibration_trajectories' if 'calibration_trajectories' in d else 'trajectories'
    trajs=d[key]; q_start=np.array(d['q_start']); period=d.get('fund_period',None)
    N=len(trajs)
    print(f"File: {json_path}")
    print(f"Trajectories: {N} | prefix: {prefix}")

    # ---- pre-check ALL trajectories first ----
    print("\nPre-checking safety of all trajectories...")
    safe_flags=[]
    for i,tr in enumerate(trajs):
        ta=np.array(tr['t']); qa=np.array(tr['q'])
        ok,reason=check_traj(ta,qa)
        safe_flags.append(ok)
        print(f"  [{i:2d}] {'safe' if ok else 'UNSAFE: '+reason}")
    n_safe=sum(safe_flags)
    print(f"\n{n_safe}/{N} trajectories are safe and will run.")
    if n_safe==0:
        print("Nothing safe to run."); return

    # ---- connect ----
    print("\nConnecting Kortex...")
    kx=Kortex(); th=threading.Thread(target=kx.loop,daemon=True); th.start()
    rclpy.init(); cmd=Commander(); time.sleep(0.5)

    est_min=N*( (period or 100)+HOMING_TIME+SETTLE_TIME )/60
    print("\n"+"="*55)
    print(f"WARNING: will run {n_safe} trajectories back-to-back (~{est_min:.0f} min)")
    print("WARNING: keep a hand near the E-STOP the ENTIRE time.")
    print("The script stops by itself if robot stalls or voltage drops.")
    print("="*55)
    input("Press Enter ONCE to start the whole batch...")

    os.makedirs(OUT_DIR,exist_ok=True)


    for i,tr in enumerate(trajs):
        if i<start_idx: continue            # added for publication: the index was read but not used
        if not safe_flags[i]:
            print(f"\n[{i}] skipped (unsafe).")
            continue
        ta=np.array(tr['t']); qa=np.array(tr['q'])
        per = period if period else ta[-1]

        print(f"\n--- Trajectory {i}/{N-1} ---")

        # homing to q_start
        cur=kx.angles_rad(); err=np.abs(cur-q_start); err=np.minimum(err,2*np.pi-err)
        if err.max()>HOME_TOL_RAD:
            print(f"  Homing (diff {err.max():.3f})...")
            cmd.home(q_start,HOMING_TIME)
            tend=time.time()+HOMING_TIME+SETTLE_TIME
            while time.time()<tend: rclpy.spin_once(cmd,timeout_sec=0.01)
            cur=kx.angles_rad(); err=np.abs(cur-q_start); err=np.minimum(err,2*np.pi-err)
            if err.max()>HOME_TOL_RAD*3:
                print(f"  STOP: homing failed (diff {err.max():.3f}). STOPPING batch.")
                break
        time.sleep(SETTLE_TIME)

        # record trajectory
        kx.start(); cmd.send(ta,qa)
        print(f"  recording {per:.0f}s...")
        deadline=time.time()+per+2.0
        while time.time()<deadline: rclpy.spin_once(cmd,timeout_sec=0.01)
        kx.stop()

        rows=np.array(kx.rows)
        # save
        fname=f"{OUT_DIR}/{prefix}_{i}.csv"
        with open(fname,'w',newline='') as f:
            w=csv.writer(f); w.writerow(header()); w.writerows(kx.rows)

        # auto-safety checks
        if len(rows)<10:
            print(f"  STOP: almost no data."); break
        moved=rows[:,3].max()-rows[:,3].min()
        vmin=rows[:,1].min()
        print(f"  saved {prefix}_{i}.csv | {len(rows)} pts | "
              f"moved {moved:.3f}rad | Vmin {vmin:.1f}")
        if moved<0.05:
            print(f"  STOP: the robot did not move (stall or fault)."); break
        if vmin<18.0:
            print(f"  STOP: voltage dropped ({vmin:.1f}V, lost power?). STOPPING."); break

        time.sleep(BETWEEN_DELAY)

    # final homing
    print("\nReturning to q_start...")
    cmd.home(q_start,HOMING_TIME)
    tend=time.time()+HOMING_TIME+SETTLE_TIME
    while time.time()<tend: rclpy.spin_once(cmd,timeout_sec=0.01)

    print("\n"+"="*55)
    print(f"Batch done. Files in {OUT_DIR}/{prefix}_*.csv")
    print("="*55)
    kx.shutdown(); cmd.destroy_node(); rclpy.shutdown()

if __name__=='__main__':
    main()
