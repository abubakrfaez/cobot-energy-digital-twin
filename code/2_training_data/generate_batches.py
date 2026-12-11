"""
Plan the random motions that train the neural network. One script for all batches.

Dissertation: Section 3.5 (Phase 2), Appendix E.
  - a motion starts and ends at the start posture and passes 2 to 4 random waypoints
  - quintic segments with zero velocity and acceleration at every waypoint
  - an unsafe motion is rejected and drawn again

All batches share this code and the limits of record_batch.py: floor 0.20 m, joint margin
0.15 rad, 1.2 rad/s and 4.0 rad/s2, at every sample, the singular value at every 10th.
The table BATCHES holds what differs between the batches.

A short segment takes long enough to stay below 4.0 rad/s2. The old scripts did not
do this, and new_H, new_I and new_J went above it.

Use   : python code/2_training_data/generate_batches.py [batch ...]
            plans the named batches, or all of them
        python code/2_training_data/generate_batches.py --check
            makes the stored plans again and compares them. Needs the training archive
Writes: rerun/plans/<batch>.json, for check_batches_safety.py and record_batch.py
Time  : about one minute for all batches

The recorded batches were planned by three scripts with the same construction and fewer
checks. What was added here changes none of the stored plans, so --check gives them
again. Only rand1 needs its old floor of 0.15 m for this.

new_F to new_J get a new random seed in every run. The plans of their recorded motions
no longer exist, and new_G was planned but not recorded. The first version of these
batches had waypoints up to pi from the start posture.
The four recordings of new_F come from that version, all recordings of new_H, new_I and
new_J from the settings below.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[2]
Q_START = np.array([-0.0, 0.261, 3.14, -2.27, 0.0, 0.96, 1.57])
BATCH_SIZE = 50
N_POINTS = 500                                  # samples of a motion, shared by its segments

# ------------------------------------------------------------ safety limits, the same for all batches
FLOOR = 0.20                                    # lowest height of the checked frames, m
BOX_LOW, BOX_HIGH = [-0.80, -0.50, FLOOR], [1.00, 0.50, 1.30]                   # x, y, z in m
BOX_FRAMES = ['half_arm_2_link', 'forearm_link', 'spherical_wrist_1_link',
              'spherical_wrist_2_link', 'bracelet_link', 'end_effector_link']
JOINT_LIMITS = {2: 2.41, 4: 2.66, 6: 2.23}      # plus and minus, rad. The other joints turn freely
JOINT_MARGIN = 0.15                             # rad
MAX_SPEED, MAX_ACC = 1.2, 4.0                   # rad/s, rad/s2
MIN_SINGULAR = 0.02
WAYPOINT_MARGIN = 0.20                          # the random waypoints keep this distance to the joint limits, rad

# ------------------------------------------------------------ what differs between the batches
# seed     start of the random sequence, None gives new motions in every run
# first    place of the batch in this sequence
# speeds   group, vmax (rad/s), number of motions in the sequence. Several groups are mixed
# vmax_is  'mean': vmax is the mean speed of a segment, which takes at least
#                  15 s divided by the number of waypoints, start and end included
#          'peak': vmax is the peak speed of a segment, which takes at least 0.6 s
# reach    largest distance of a waypoint from the start posture, every joint (rad)
# peak     allowed peak speed as the old scripts measured it, see is_safe (rad/s)
RANDOM = dict(seed=42, speeds=[('slow', 0.5, 67), ('medium', 0.8, 67), ('fast', 1.2, 66)],
              vmax_is='mean', reach=0.7, peak=(0, 1.30))
ADDITIONAL = dict(seed=43, speeds=[('medium', 0.9, 50), ('fast', 1.2, 50)],
                  vmax_is='peak', reach=3.14159, peak=(0, 1.35))
ONE_SPEED = dict(seed=None, first=0, vmax_is='peak', reach=0.5)

BATCHES = {
    'rand1': dict(RANDOM, first=0),
    'rand2': dict(RANDOM, first=50),
    'add_batch1': dict(ADDITIONAL, first=0),
    'add_batch2': dict(ADDITIONAL, first=50),
    'new_F': dict(ONE_SPEED, speeds=[('slow', 0.5, 50)], peak=(0.30, 0.65)),
    'new_G': dict(ONE_SPEED, speeds=[('med_slow', 0.7, 50)], peak=(0.55, 0.85)),
    'new_H': dict(ONE_SPEED, speeds=[('medium', 0.9, 50)], peak=(0.75, 1.05)),
    'new_I': dict(ONE_SPEED, speeds=[('med_fast', 1.1, 50)], peak=(0.95, 1.20)),
    'new_J': dict(ONE_SPEED, speeds=[('fast', 1.2, 50)], peak=(1.05, 1.25)),
}

# the plans in data/training/plans and the floor they were made with, for --check
STORED = {'rand1': 0.15, 'rand2': 0.20, 'add_batch1': 0.20, 'add_batch2': 0.20}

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


# ============================================================ one motion

def waypoint_range(reach):
    """Smallest and largest angle of a waypoint for each joint."""
    ranges = []
    for joint, angle in enumerate(Q_START, start=1):
        low, high = angle - reach, angle + reach
        if joint in JOINT_LIMITS:
            limit = JOINT_LIMITS[joint] - WAYPOINT_MARGIN
            low, high = max(low, -limit), min(high, limit)
        ranges.append((low, high))
    return ranges


def draw_motion(batch, vmax, rng):
    """Time, joint angles and number of segments of a motion through random waypoints."""
    ranges = waypoint_range(batch['reach'])
    inner = [np.array([rng.uniform(low, high) for low, high in ranges]) for _ in range(rng.integers(2, 5))]
    waypoints = [Q_START, *inner, Q_START]
    segments = len(waypoints) - 1
    times, angles, start = [], [], 0.0
    for k in range(segments):
        a, b = waypoints[k], waypoints[k + 1]
        distance = np.max(np.abs(b - a))        # of the joint that moves most
        if batch['vmax_is'] == 'mean':
            duration = max(distance/vmax, 15.0/len(waypoints))
        else:                                   # the peak of a quintic segment is 1.875 times its mean speed
            duration = max(1.875*distance/vmax, 0.6)
        # its peak acceleration is 5.77 distance/duration^2. Added for publication: a segment
        # takes long enough to stay below MAX_ACC. Short fast segments become slower
        duration = max(duration, np.sqrt(10/np.sqrt(3)*distance/MAX_ACC))
        t = np.linspace(0, duration, N_POINTS//segments, endpoint=k == segments - 1)
        s = t/duration
        times.append(t + start)
        angles.append(a + (b - a)*(6*s**5 - 15*s**4 + 10*s**3)[:, None])
        start += duration
    return np.concatenate(times), np.vstack(angles), segments


def is_safe(t, q, batch, floor):
    """Check one motion. Returns the answer and the peak speed."""
    speed = np.gradient(q, t, axis=0)
    # The old scripts measured speed and acceleration with one time step for the whole motion,
    # the median. Segments with another step come out too fast or too slow. This measure decided
    # which random motions were used, so it stays as a filter. Safety uses the real time stamps.
    step = np.median(np.diff(t))
    measured = np.gradient(q, step, axis=0)
    low, high = batch['peak']
    safe = (low <= np.max(np.abs(measured)) <= high
            and np.max(np.abs(np.gradient(measured, step, axis=0))) <= MAX_ACC
            and np.max(np.abs(speed)) <= MAX_SPEED
            and np.max(np.abs(np.gradient(speed, t, axis=0))) <= MAX_ACC
            and all(np.max(np.abs(q[:, joint - 1])) <= limit - JOINT_MARGIN for joint, limit in JOINT_LIMITS.items())
            and all(inside_box(x, floor) for x in q)
            and all(singular_value(x) >= MIN_SINGULAR for x in q[::10]))
    return safe, float(np.max(np.abs(speed)))


# ============================================================ one batch

def plan(name, floor=FLOOR, seed=None):
    """The 50 motions of a batch. The motions before it in the sequence are drawn too."""
    batch = BATCHES[name]
    rng = np.random.default_rng(batch['seed'] if seed is None else seed)
    schedule = [(group, vmax) for group, vmax, number in batch['speeds'] for _ in range(number)]
    if len(batch['speeds']) > 1:
        rng.shuffle(schedule)
    motions = []
    while len(motions) < batch['first'] + BATCH_SIZE:
        group, vmax = schedule[len(motions)]
        t, q, segments = draw_motion(batch, vmax, rng)
        safe, peak = is_safe(t, q, batch, floor)
        if safe:
            motions.append(dict(t=t.tolist(), q=q.tolist(), vmax=vmax, group=group, segments=segments, peak_vel=peak))
    return motions[batch['first']:]


def save(name):
    """Plan a batch and write it in the format of record_batch.py."""
    motions = plan(name)
    file = ROOT/f'rerun/plans/{name}.json'
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(dict(
        q_start=Q_START.tolist(), fund_period=None, n_points=N_POINTS, floor=FLOOR,
        joint_order=[f'joint_{i}' for i in range(1, 8)], trajectories=motions)))
    peaks = [motion['peak_vel'] for motion in motions]
    print(f'{name:<11} {len(motions)} motions, peak speed {min(peaks):.2f} to {max(peaks):.2f} rad/s, '
          f'saved in {file.relative_to(ROOT)}')


def check():
    """Make the stored plans again and compare time and joint angles. True if all are equal."""
    folder = ROOT/'data/training/plans'
    if not folder.exists():
        sys.exit('--check needs training_recordings_raw.tar, see data/README.md')
    all_equal = True
    for name, floor in STORED.items():
        stored = json.loads((folder/f'{name}.json').read_text())['trajectories']
        differences = []
        for old, new in zip(stored, plan(name, floor)):
            old, new = [np.column_stack([motion['t'], motion['q']]) for motion in (old, new)]
            differences.append(np.max(np.abs(old - new)) if old.shape == new.shape else np.inf)
        equal = sum(d < 1e-9 for d in differences)
        all_equal &= equal == len(stored)
        print(f'{name:<11} floor {floor:.2f} m: {equal} of {len(stored)} motions equal, '
              f'largest difference {max(differences):.0e}')
    return all_equal


def main():
    names = sys.argv[1:]
    if names == ['--check']:
        sys.exit(0 if check() else 1)
    if unknown := [name for name in names if name not in BATCHES]:
        sys.exit(f"Unknown: {' '.join(unknown)}. The batches are: {' '.join(BATCHES)}")
    for name in names or BATCHES:
        save(name)
    print('\nCheck the plans with check_batches_safety.py. Run a batch in the laboratory with, for example:\n'
          '  python code/2_training_data/record_batch.py rerun/plans/rand1.json rand1')


if __name__ == '__main__':
    main()
