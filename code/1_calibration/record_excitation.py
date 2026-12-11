"""
Record the motions that calibrate the rigid-body model. One script for the slow, the
medium and the fast set.

Dissertation: Section 3.4 (Phase 1), Appendix C.
  - each joint follows a Fourier series with random coefficients. The motion fades in at
    the start and out at the end, so that it starts and ends at rest
  - joint limits, safety box, speed, acceleration and singularity are checked before
    the arm moves. An unsafe motion is rejected and the next random seed is tried
  - one test motion runs first, and the operator confirms before the others follow

Use   : python code/1_calibration/record_excitation.py slow|medium|fast
            plans a set from the current posture of the arm and records it
        python code/1_calibration/record_excitation.py --check
            plans the stored motions again with their old settings and compares them.
            Needs the calibration archive, but no robot and no ROS2
Needs : a Kinova Gen3 with the ROS2 driver running (topic /joint_states and controller
        /joint_trajectory_controller)
Writes: rerun/recordings/calibration/, one CSV file per motion, and
        <set>_trajectories.json with the plans

Three things were added for publication: a floor of 0.20 m instead of 0.15 m, the
acceleration limit, and the fade at the end. The recorded motions had only faded in.
They ended at the start posture, but at up to 0.8 rad/s, and the arm stopped abruptly.
New motions therefore differ from the recorded ones. The slow set now also starts with
one test motion and checks joint 4, as the other two did.

The table asks for seven fast motions. From the start posture of the study only the two
of the base group passed the old checks. These two are the fast set of the dissertation.
With the fade at the end, one motion of the wrist group passes as well.

SAFETY: this script moves a real arm. Keep a hand on the emergency stop.
"""
# compatibility patch: older packages expect these names in collections
import collections
import collections.abc
for _n in ['MutableMapping', 'MutableSequence', 'Iterable', 'Mapping', 'Sequence']:
    setattr(collections, _n, getattr(collections.abc, _n))

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pinocchio as pin

CHECK = '--check' in sys.argv
if not CHECK:
    import rclpy
    from builtin_interfaces.msg import Duration
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT/'rerun/recordings/calibration'   # published recordings are never overwritten
JOINTS = [f'joint_{i}' for i in range(1, 8)]
MAX_ATTEMPTS = 4000                             # random seeds tried for each group

# ------------------------------------------------------------ safety limits, the same for all sets
FLOOR = 0.20                                    # lowest height of the checked frames, m
OLD_FLOOR = 0.15                                # of the recorded motions, for --check
BOX_LOW, BOX_HIGH = [-0.80, -0.50, FLOOR], [1.00, 0.50, 1.30]                   # x, y, z in m
BOX_FRAMES = ['half_arm_2_link', 'forearm_link', 'spherical_wrist_1_link',
              'spherical_wrist_2_link', 'bracelet_link', 'end_effector_link']
JOINT_LIMITS = {2: 2.41, 4: 2.66, 6: 2.23}      # plus and minus, rad. The other joints turn freely
MAX_ACC = 4.0                                   # rad/s2, the same in all sets
MAX_START_4 = 2.4                               # joint 4 must start at least this far inside, rad

# ------------------------------------------------------------ what differs between the sets
# file       name of the recordings
# period     period of the Fourier series and duration of a motion (s)
# points     samples of the plan
# harmonics  sine and cosine pairs per joint
# amplitude  amplitude of the series (rad)
# ramp       the motion fades in during this time, and out at the end (s)
# speed      largest joint speed (rad/s)
# margin     distance to the limits of joints 2, 4 and 6 (rad)
# singular   smallest singular value of the Jacobian, tested at every n-th sample
# seed       first random seed
# groups     name, number of motions, joints with the full amplitude, amplitude factor of the others
EVERY, BASE, WRIST = range(7), range(3), range(3, 7)                            # joints, counted from 0
SETS = {
    'slow': dict(file='calib_traj', period=100.0, points=500, harmonics=5, amplitude=np.pi/6, ramp=8.0,
                 speed=0.5, margin=0.15, singular=(0.02, 10), seed=0,
                 groups=[('calibration', 20, EVERY, 1.0), ('validation', 1, EVERY, 1.0)]),
    'medium': dict(file='medium_traj', period=30.0, points=400, harmonics=6, amplitude=np.pi/4, ramp=6.0,
                   speed=0.8, margin=0.15, singular=(0.02, 10), seed=1000,
                   groups=[('base', 3, BASE, 0.1), ('wrist', 2, WRIST, 0.1), ('full', 2, EVERY, 1.0)]),
    'fast': dict(file='fast_traj', period=20.0, points=350, harmonics=6, amplitude=np.pi/3, ramp=5.0,
                 speed=1.0, margin=0.20, singular=(0.025, 8), seed=5000,
                 groups=[('base', 2, BASE, 0.1), ('wrist', 3, WRIST, 0.1), ('full', 2, EVERY, 1.0)]),
}

# ============================================================ robot model

MODEL = pin.buildModelFromUrdf(str(ROOT/'models/gen3_2f85.urdf'))
DATA = MODEL.createData()
ARM_JOINTS = [MODEL.joints[MODEL.getJointId(f'gen3_joint_{i}')] for i in range(1, 8)]
BOX_IDS = [MODEL.getFrameId('gen3_' + name) for name in BOX_FRAMES]
TOOL_ID = MODEL.getFrameId('gen3_end_effector_link')


def configuration(q):
    """Configuration of the model for seven joint angles."""
    x = pin.neutral(MODEL)
    for angle, joint in zip(q, ARM_JOINTS):
        if joint.nq == 2:                       # joint without limits: cosine and sine
            x[joint.idx_q], x[joint.idx_q + 1] = np.cos(angle), np.sin(angle)
        else:
            x[joint.idx_q] = angle
    return x


def inside_box(q, floor):
    """True if all checked frames lie inside the safety box."""
    pin.forwardKinematics(MODEL, DATA, configuration(q))
    pin.updateFramePlacements(MODEL, DATA)
    low, high = np.array(BOX_LOW[:2] + [floor]), np.array(BOX_HIGH)
    return all(np.all((low <= DATA.oMf[i].translation) & (DATA.oMf[i].translation <= high)) for i in BOX_IDS)


def singular_value(q):
    """Smallest singular value of the Jacobian. Zero is a singular posture."""
    x = configuration(q)
    pin.computeJointJacobians(MODEL, DATA, x)
    pin.framesForwardKinematics(MODEL, DATA, x)
    jacobian = pin.getFrameJacobian(MODEL, DATA, TOOL_ID, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    return np.linalg.svd(jacobian[:, :7], compute_uv=False)[-1]


# ============================================================ plan

def draw_motion(s, seed, q_start, full, factor, fade_out=True):
    """Time and joint angles of one random motion that starts and ends at q_start."""
    rng = np.random.default_rng(seed)
    sines, cosines = [rng.uniform(-1, 1, (7, s['harmonics'])) for _ in range(2)]
    t = np.linspace(0, s['period'], s['points'])
    w = 2*np.pi/s['period']
    ramp = np.clip(t/s['ramp'], 0, 1)
    if fade_out:
        ramp = ramp*np.clip((s['period'] - t)/s['ramp'], 0, 1)
    q = np.zeros((s['points'], 7))
    for j in range(7):
        signal = np.zeros(s['points'])
        for k in range(1, s['harmonics'] + 1):
            signal += sines[j, k - 1]*np.sin(k*w*t) + cosines[j, k - 1]*np.cos(k*w*t)
        signal = signal/np.max(np.abs(signal))*s['amplitude']
        q[:, j] = q_start[j] + (signal - signal[0])*ramp*(1.0 if j in full else factor)
    return t, q


def is_safe(s, t, q, floor):
    """Check one motion."""
    smallest, step = s['singular']
    dt = t[1] - t[0]
    return (all(np.max(np.abs(q[:, joint - 1])) <= limit - s['margin'] for joint, limit in JOINT_LIMITS.items())
            and np.max(np.abs(np.diff(q, axis=0)))/dt <= s['speed']
            and np.max(np.abs(np.diff(q, 2, axis=0)))/dt**2 <= MAX_ACC
            and all(inside_box(x, floor) for x in q)
            and all(singular_value(x) >= smallest for x in q[::step]))


def plan(name, q_start, old=False):
    """The motions of one set, in the order of the recording. old: settings of the recorded motions."""
    s = SETS[name]
    floor = OLD_FLOOR if old else FLOOR
    motions, seed = [], s['seed']
    for group, number, full, factor in s['groups']:
        if group == 'validation':
            seed += 100                         # far from the seeds of the calibration motions
        last, found = seed + MAX_ATTEMPTS, 0
        while found < number and seed < last:
            t, q = draw_motion(s, seed, q_start, full, factor, fade_out=not old)
            if is_safe(s, t, q, floor):
                found += 1
                file = 'validation_traj' if group == 'validation' else f"{s['file']}_{len(motions) + 1}"
                motions.append(dict(file=file, group=group, seed=seed, t=t.tolist(), q=q.tolist()))
            seed += 1
        print(f'  {group}: {found} of {number} motions')
    return motions


def check():
    """Plan the stored motions again and compare them. True if all are equal."""
    folder = ROOT/'data/calibration/plans'
    if not folder.exists():
        sys.exit('--check needs calibration_recordings_raw.tar, see data/README.md')
    all_equal = True
    for name in SETS:
        stored = json.loads((folder/('trajectories.json' if name == 'slow' else f'{name}_trajectories.json')).read_text())
        old = stored['calibration_trajectories'] + [stored['validation_trajectory']] if name == 'slow' else stored['trajectories']
        print(name)
        new = plan(name, stored['q_start'], old=True)
        equal = sum(a['seed'] == b['seed'] and np.allclose(a['t'], b['t'], rtol=0, atol=1e-9)
                    and np.allclose(a['q'], b['q'], rtol=0, atol=1e-9) for a, b in zip(old, new))
        all_equal &= equal == len(old) == len(new)
        print(f'  {equal} of {len(old)} stored motions equal')
    return all_equal


# ============================================================ record

if not CHECK:
    class Recorder(Node):
        """Sends a motion through ROS2 and stores the joint states while it runs."""

        def __init__(self):
            super().__init__('excitation_recorder')
            self.rows, self.start, self.posture = [], None, None
            states = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=100)
            self.create_subscription(JointState, '/joint_states', self.receive, states)
            self.publisher = self.create_publisher(
                JointTrajectory, '/joint_trajectory_controller/joint_trajectory', 10)

        def receive(self, message):
            order = {name: i for i, name in enumerate(message.name)}
            try:
                position, velocity, torque = [[values[order[joint]] for joint in JOINTS]
                                              for values in (message.position, message.velocity, message.effort)]
            except (KeyError, IndexError):
                return
            self.posture = position
            if self.start is not None:
                self.rows.append([time.time() - self.start] + position + velocity + torque)

        def wait(self, seconds):
            """Receive joint states for some time."""
            end = time.time() + seconds
            while time.time() < end:
                rclpy.spin_once(self, timeout_sec=0.01)

        def run(self, motion, duration):
            """Run one motion and return the recorded rows: time, positions, velocities, torques."""
            message = JointTrajectory()
            message.joint_names = JOINTS
            for t, q in zip(motion['t'], motion['q']):
                point = JointTrajectoryPoint()
                point.positions = list(q)
                point.time_from_start = Duration(sec=int(t), nanosec=int((t - int(t))*1e9))
                message.points.append(point)
            self.rows, self.start = [], time.time()
            self.publisher.publish(message)
            self.wait(duration + 2.0)
            self.start = None
            return self.rows


def record(node, name):
    """Plan one set from the current posture and record it."""
    for _ in range(30):                         # up to three seconds
        if node.posture is not None:
            break
        node.wait(0.1)
    if node.posture is None:
        print('STOP: could not read the posture of the arm.')
        return
    q_start = list(node.posture)
    print(f'Start posture: {[round(q, 3) for q in q_start]}')
    if abs(q_start[3]) > MAX_START_4:
        print('STOP: joint 4 is close to its limit. Move the arm to another posture first.')
        return

    s = SETS[name]
    print(f"Planning the {name} set: {s['period']:.0f} s per motion, at most {s['speed']} rad/s")
    motions = plan(name, q_start)
    if not motions:
        print('STOP: no safe motion found.')
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR/f'{name}_trajectories.json').write_text(json.dumps(dict(
        q_start=q_start, fund_period=s['period'], n_points=s['points'], floor=FLOOR,
        joint_order=JOINTS, trajectories=motions)))

    print(f"\nWARNING: {len(motions)} motions, about {len(motions)*(s['period'] + 4)/60:.0f} min.")
    print('WARNING: watch the arm and keep a hand on the emergency stop the whole time.')
    input('Press Enter to run one test motion (Ctrl+C to cancel)...')
    for i, motion in enumerate(motions):
        if i == 1 and input("Did it look safe? Type 'y' to run the others: ").strip().lower() != 'y':
            print('Stopped after the test motion.')
            return
        rows = node.run(motion, s['period'])
        with open(OUT_DIR/f"{motion['file']}.csv", 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['t'] + [f'{value}{j}' for value in ('q', 'qd', 'tau') for j in range(1, 8)])
            writer.writerows(rows)
        moved = float(np.ptp(np.array(rows)[:, 1:5], axis=0).sum()) if len(rows) >= 10 else 0.0
        print(f"  {motion['file']} ({motion['group']}): {len(rows)} samples, joints 1 to 4 moved {moved:.2f} rad")
        if moved < 0.1:
            print('STOP: the arm did not move. Check it before you continue.')
            return
        time.sleep(2.0)
    print(f'Done. The recordings are in {OUT_DIR.relative_to(ROOT)}/')


def main():
    if CHECK:
        sys.exit(0 if check() else 1)
    if len(sys.argv) != 2 or sys.argv[1] not in SETS:
        sys.exit(f"Use: python record_excitation.py {'|'.join(SETS)}  or  --check")
    rclpy.init()
    node = Recorder()
    try:
        record(node, sys.argv[1])
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
