"""
Check every motion of the study against the safety limits of Appendix C.1.

The scripts that planned and recorded the motions did not all have the same checks.
This script applies one set of limits to all motions, at every sample. It was written
after the dissertation.

Part 1, planned motions:
  joint margin     distance of joints 2, 4 and 6 to their position limits (rad)
  speed, acc       largest joint speed and acceleration (rad/s, rad/s2)
  safety box       extreme positions of the six checked frames (m)
  singular value   smallest singular value of the Jacobian
  capsule          smallest distance between the capsules of generate_candidates.py (m).
                   That script rejects a motion below zero
  surface          only with --meshes: smallest distance between the real surfaces of
                   links that are not neighbours, gripper included (m). Zero is contact
  lowest point     only with --meshes: lowest point of the links behind joint 2 (m)
Part 2, recordings:
  torque that the calibrated model does not explain. A contact shows as a value far
  above the other recordings of the same batch. Also the largest speed and acceleration
  of the arm, from the measured joint speed

The 60 motions of the session come with the repository. The 30 calibration motions and
the 325 training motions need the two archives (see data/README.md) and are skipped
without them. The plans of new_F, new_H, new_I and new_J do not exist any more. Part 1
uses their recordings instead, without speed and acceleration.

--meshes needs the folder with the ROS2 packages kortex_description and
robotiq_description, which hold the surfaces of the links. The wrist camera is not
part of the check.

Use   : python code/check_safety.py [--meshes /opt/ros/humble/share]
Writes: safety_check.csv    part 1, one row per motion
        contact_search.csv  part 2, one row per recording
        into results/tables/. A run without the archives or without --meshes writes
        into rerun/, so that the published tables stay complete
Time  : one minute, with --meshes eight minutes (14 processes)
"""
import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin
from scipy.signal import butter, filtfilt
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT/'data'

parser = argparse.ArgumentParser()
parser.add_argument('--meshes', help='folder with kortex_description and robotiq_description')
MESHES = parser.parse_known_args()[0].meshes

# ------------------------------------------------------------ limits of Appendix C.1
JOINT_LIMITS = {2: 2.41, 4: 2.66, 6: 2.23}      # plus and minus, rad. The other joints turn freely
JOINT_MARGIN = 0.15                             # rad
MAX_SPEED = 1.2                                 # rad/s
MAX_ACC = 4.0                                   # rad/s2
MIN_SINGULAR = 0.02
BOX = dict(x=(-0.80, 1.00), y=(-0.50, 0.50), z=(0.20, 1.30))                    # m
BOX_FRAMES = ['half_arm_2_link', 'forearm_link', 'spherical_wrist_1_link',
              'spherical_wrist_2_link', 'bracelet_link', 'end_effector_link']

ARM_LINKS = ['shoulder_link', 'half_arm_1_link', 'half_arm_2_link', 'forearm_link',
             'spherical_wrist_1_link', 'spherical_wrist_2_link', 'bracelet_link']
# ------------------------------------------------------------ capsules of generate_candidates.py
CAPSULE_FRAMES = ['base_link'] + ARM_LINKS + ['end_effector_link']
CAPSULE_RADIUS = [0.035, 0.035, 0.032, 0.032, 0.028, 0.028, 0.028, 0.025]       # m
CAPSULE_PAIRS = [(i, j) for i in range(8) for j in range(i + 2, 8)]


# ============================================================ robot model

def load_robot():
    """Arm model with the calibrated masses and, with --meshes, the surfaces of its links."""
    root = ET.parse(ROOT/'models/gen3_2f85.urdf').getroot()
    if MESHES:
        # the URDF names the files with the paths of another computer
        for link in root.iter('link'):
            for collision in link.findall('collision'):
                mesh = collision.find('geometry/mesh')
                file = Path(MESHES)/re.sub(r'^.*?/share/', '', mesh.get('filename')) if mesh is not None else None
                if file is not None and file.exists():
                    mesh.set('filename', str(file))
                else:                           # the wrist camera and its bracket
                    link.remove(collision)
    urdf = ET.tostring(root, encoding='unicode')
    model = pin.buildModelFromXML(urdf)
    surfaces = pin.buildGeomFromUrdfString(model, urdf, pin.GeometryType.COLLISION) if MESHES else None

    for link, mass in zip(ARM_LINKS, CALIBRATION['mass']):
        joint = model.frames[model.getFrameId('gen3_' + link)].parentJoint
        inertia = model.inertias[joint]
        model.inertias[joint] = pin.Inertia(mass, inertia.lever, inertia.inertia)
    return model, surfaces


CALIBRATION = json.load(open(ROOT/'models/calibration/calib_pinocchio_20pct.json'))['arrays']
MODEL, SURFACES = load_robot()
DATA = MODEL.createData()
ARM_JOINTS = [MODEL.joints[MODEL.getJointId(f'gen3_joint_{i}')] for i in range(1, 8)]
BOX_IDS = [MODEL.getFrameId('gen3_' + name) for name in BOX_FRAMES]
CAPSULE_IDS = [MODEL.getFrameId('gen3_' + name) for name in CAPSULE_FRAMES]
TOOL_ID = MODEL.getFrameId('gen3_end_effector_link')


def configuration(q):
    """Configuration of the model for seven joint angles. The gripper stays open."""
    x = pin.neutral(MODEL)
    for angle, joint in zip(q, ARM_JOINTS):
        if joint.nq == 2:                       # joint without limits: cosine and sine
            x[joint.idx_q], x[joint.idx_q + 1] = np.cos(angle), np.sin(angle)
        else:
            x[joint.idx_q] = angle
    return x


def segment_distance(p1, q1, p2, q2):
    """Smallest distance between two line segments: inside both, or at one of the four ends."""
    u, v, w = q1 - p1, q2 - p2, p1 - p2
    a, b, c, d, e = u @ u, u @ v, v @ v, u @ w, v @ w
    candidates = []
    if a*c - b*b > 1e-12:
        s, t = (b*e - c*d)/(a*c - b*b), (a*e - b*d)/(a*c - b*b)
        if 0 <= s <= 1 and 0 <= t <= 1:
            candidates.append((s, t))
    for s in (0, 1):
        candidates.append((s, np.clip((e + s*b)/c, 0, 1)))
    for t in (0, 1):
        candidates.append((np.clip((t*b - d)/a, 0, 1), t))
    return min(np.linalg.norm(w + s*u - t*v) for s, t in candidates)


def capsule_distance():
    """Smallest distance between two capsules in the current posture."""
    p = [DATA.oMf[i].translation.copy() for i in CAPSULE_IDS]
    return min(segment_distance(p[i], p[i+1], p[j], p[j+1]) - CAPSULE_RADIUS[i] - CAPSULE_RADIUS[j]
               for i, j in CAPSULE_PAIRS)


class Surfaces:
    """Distances between the real surfaces of the links."""

    def __init__(self):
        import coal
        self.coal = coal
        self.data = SURFACES.createData()
        self.shapes = [o.geometry for o in SURFACES.geometryObjects]
        self.names = [MODEL.frames[o.parentFrame].name.replace('gen3_', '', 1) for o in SURFACES.geometryObjects]
        links = ['base_link'] + ARM_LINKS
        if 'base_link' not in self.names:
            sys.exit(f'The surfaces of the arm are not in {MESHES}')
        number = [links.index(n) if n in links else 7 for n in self.names]      # 7: bracelet and gripper
        everything = range(len(number))
        self.pairs = np.array([(i, j) for i in everything for j in everything if number[j] - number[i] > 1])
        points = [np.array(shape.vertices()).reshape(-1, 3) for shape in self.shapes]
        self.centre = [(p.max(axis=0) + p.min(axis=0))/2 for p in points]
        self.radius = np.array([np.linalg.norm(p - c, axis=1).max() for p, c in zip(points, self.centre)])
        self.hull = {i: points[i][ConvexHull(points[i]).vertices] for i in everything if number[i] >= 2}

    def update(self):
        """Use the posture that was last given to the model."""
        pin.updateGeometryPlacements(MODEL, DATA, SURFACES, self.data)

    def lowest_point(self):
        poses = self.data.oMg
        return min((points @ poses[i].rotation[2]).min() + poses[i].translation[2]
                   for i, points in self.hull.items())

    def distance(self):
        """Smallest distance and the two links. Pairs whose enclosing spheres are further apart are skipped."""
        poses = self.data.oMg
        centre = np.array([poses[i].act(c) for i, c in enumerate(self.centre)])
        i, j = self.pairs.T
        at_least = np.linalg.norm(centre[i] - centre[j], axis=1) - self.radius[i] - self.radius[j]
        smallest, links = np.inf, ''
        for k in np.argsort(at_least):
            if at_least[k] >= smallest:
                break
            a, b = [int(n) for n in self.pairs[k]]
            pose_a, pose_b = [self.coal.Transform3s(poses[n].rotation, poses[n].translation) for n in (a, b)]
            d = self.coal.distance(self.shapes[a], pose_a, self.shapes[b], pose_b,
                                   self.coal.DistanceRequest(), self.coal.DistanceResult())
            if d < smallest:
                smallest, links = max(d, 0.0), f'{self.names[a]} - {self.names[b]}'
        return smallest, links


surfaces = Surfaces() if MESHES else None


# ============================================================ part 1, planned motions

def planned_motions():
    """One entry per motion. new_* has no plan, so its recordings are used."""
    motions = []

    def add(motion, stage, plan, plan_index):
        motions.append(dict(motion=motion, stage=stage, checked='plan', plan_index=plan_index,
                            t=plan['t'], q=plan['q']))

    plans = DATA_DIR/'calibration/plans'
    if plans.exists():
        slow = json.load(open(plans/'trajectories.json'))
        for i, plan in enumerate(slow['calibration_trajectories']):
            add(f'calib_traj_{i + 1}', 'calibration', plan, i)
        add('validation_traj', 'calibration', slow['validation_trajectory'], None)
        for speed in ('medium', 'fast'):
            for i, plan in enumerate(json.load(open(plans/f'{speed}_trajectories.json'))['trajectories']):
                if (DATA_DIR/f'calibration/{speed}_traj_{i + 1}.csv.xz').exists():
                    add(f'{speed}_traj_{i + 1}', 'calibration', plan, i)
    else:
        print('calibration motions skipped, the archive is not extracted')

    plans = DATA_DIR/'training/plans'
    if plans.exists():
        batches = {f.stem: json.load(open(f))['trajectories'] for f in plans.glob('*.json')}
        for name in pd.read_csv(DATA_DIR/'processed/training_dataset_full.csv').trajectory:
            batch, i = name.rsplit('_', 1)
            if batch in batches:
                add(name, 'training', batches[batch][int(i)], int(i))
            else:
                d = pd.read_csv(DATA_DIR/f'training/{name}.csv.xz').iloc[::20]
                q = np.unwrap(d[[f'pos{k}' for k in range(1, 8)]].values, axis=0)
                motions.append(dict(motion=name, stage='training', checked='recording', plan_index=None,
                                    t=d.t.values, q=q))
        add('add_batch2_39', 'stopped, not in the data set', batches['add_batch2'][39], 39)
    else:
        print('training motions skipped, the archive is not extracted')

    selected = json.load(open(DATA_DIR/'candidates/lab_trajectories_ABLATION_V3.json'))['trajectories']
    for i, plan in enumerate(selected):
        t = np.array(plan['t'])
        keep = np.concatenate(([True], np.diff(t) > 1e-9))
        name = '_'.join([plan['task'].split('_')[0], plan['pool'],
                         '+'.join(plan['models_selecting']), '+'.join(plan['kinds_selecting'])])
        add(name, 'session', dict(t=t[keep], q=np.array(plan['q'])[keep]), i)
    return motions


def check_motion(motion):
    """Extreme values of one motion over all samples."""
    t, q = np.asarray(motion.pop('t'), float), np.asarray(motion.pop('q'), float)
    is_plan = motion['checked'] == 'plan'
    speed = np.gradient(q, t, axis=0)
    acc = np.gradient(speed, t, axis=0)
    frames, singular, capsule, surface, lowest = [], [], [], [], []
    for k in range(len(q)):
        pin.computeJointJacobians(MODEL, DATA, configuration(q[k]))
        pin.updateFramePlacements(MODEL, DATA)
        frames.append([DATA.oMf[i].translation.copy() for i in BOX_IDS])
        jacobian = pin.getFrameJacobian(MODEL, DATA, TOOL_ID, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:, :7]
        singular.append(np.linalg.svd(jacobian, compute_uv=False)[-1])
        capsule.append(capsule_distance())
        if surfaces and (is_plan or k % 4 == 0):                # recordings: 25 times per second
            surfaces.update()
            surface.append(surfaces.distance() + (t[k],))
            lowest.append(surfaces.lowest_point())

    low, high = np.min(frames, axis=(0, 1)), np.max(frames, axis=(0, 1))
    result = dict(motion, samples=len(q), duration_s=t[-1] - t[0],
                  joint_margin_rad=min(limit - np.abs(q[:, j - 1]).max() for j, limit in JOINT_LIMITS.items()),
                  speed_rad_s=np.abs(speed).max() if is_plan else np.nan,
                  acc_rad_s2=np.abs(acc).max() if is_plan else np.nan,
                  x_min=low[0], x_max=high[0], y_min=low[1], y_max=high[1], z_min=low[2], z_max=high[2],
                  singular_value=min(singular), singular_value_every_10th=min(singular[::10]),
                  capsule_distance_m=min(capsule))
    if surfaces:
        distance, links, time = min(surface)
        result.update(surface_distance_m=distance, closest_links=links, closest_time_s=time, lowest_point_m=min(lowest))
    return result


def batch_names(d):
    """Name of the group of each motion: batch of the training motions, else the stage."""
    batch = d.motion.str.replace(r'_\d+$', '', regex=True)
    return np.select([d.stage == 'training', d.stage.isin(['session', 'calibration'])], [batch, d.stage], d.motion)


def report_motions(d, folder):
    outside = pd.DataFrame(dict(
        margin=d.joint_margin_rad < JOINT_MARGIN - 1e-9,
        speed=d.speed_rad_s > MAX_SPEED,
        acc=d.acc_rad_s2 > MAX_ACC,
        floor=d.z_min < BOX['z'][0],
        box_sides=((d.x_min < BOX['x'][0]) | (d.x_max > BOX['x'][1]) | (d.y_min < BOX['y'][0])
                   | (d.y_max > BOX['y'][1]) | (d.z_max > BOX['z'][1])),
        singular=d.singular_value < MIN_SINGULAR,
        capsule=d.capsule_distance_m < 0))
    if surfaces:
        outside['surface'] = d.surface_distance_m <= 0
    d['outside'] = [', '.join(outside.columns[row]) for row in outside.values]
    d['plan_index'] = d.plan_index.astype('Int64')
    d.round(5).to_csv(folder/'safety_check.csv', index=False)

    groups = d.groupby(batch_names(d), sort=False)
    worst = dict(motions=groups.size(), margin=groups.joint_margin_rad.min(), speed=groups.speed_rad_s.max(),
                 acc=groups.acc_rad_s2.max(), floor=groups.z_min.min(), singular=groups.singular_value.min(),
                 every_10th=groups.singular_value_every_10th.min(), capsule=groups.capsule_distance_m.min())
    if surfaces:
        worst.update(surface=groups.surface_distance_m.min(), lowest=groups.lowest_point_m.min())
    print('\nworst value (limits: margin 0.15, speed 1.2, acc 4.0, floor 0.20, singular 0.02, capsule 0, surface 0)')
    print(pd.DataFrame(worst).round(3).to_string())
    print('\nnumber of motions outside a limit')
    print(outside.groupby(batch_names(d), sort=False).sum().astype(int).to_string())


# ============================================================ part 2, recordings

def unexplained_torque(file):
    """
    Largest difference between measured and calculated joint torque, both after a 5 Hz filter.
    The median difference of each joint is taken out, because it is an offset of the sensor.
    """
    d = pd.read_csv(file)
    if 'q1' in d:                               # calibration recordings, 1,000 Hz
        position, velocity, reduce = 'q', 'qd', 10
    else:                                       # about 2,000 Hz
        position, velocity, reduce = 'pos', 'vel', 20
    d = d.iloc[::reduce]
    t = d.t.values
    rate = 1/np.median(np.diff(t))
    b, a = butter(3, min(5/(rate/2), 0.99))

    def smooth(x):
        return filtfilt(b, a, x, axis=0)

    q, qd, tau = [d[[f'{name}{k}' for k in range(1, 8)]].values for name in (position, velocity, 'tau')]
    q, qd, tau = smooth(np.unwrap(q, axis=0)), smooth(qd), -smooth(tau)         # the robot uses the opposite sign
    qdd = smooth(np.gradient(qd, t, axis=0))

    columns = [joint.idx_v for joint in ARM_JOINTS]
    v, acc = np.zeros(MODEL.nv), np.zeros(MODEL.nv)
    calculated = np.empty_like(q)
    for k in range(len(t)):
        v[columns], acc[columns] = qd[k], qdd[k]
        calculated[k] = pin.rnea(MODEL, DATA, configuration(q[k]), v, acc)[columns]
    calculated += np.array(CALIBRATION['Fv'])*qd + np.array(CALIBRATION['Fc'])*np.sign(qd)

    difference = tau - calculated
    difference = np.abs(difference - np.median(difference, axis=0))
    k, j = np.unravel_index(np.argmax(difference), difference.shape)
    name, folder = file.name.removesuffix('.csv.xz'), file.parent.name
    return dict(recording=name, group=name.rsplit('_', 1)[0] if folder == 'training' else folder,
                torque_Nm=difference[k, j], joint=j + 1, time_s=t[k], speed_filtered_rad_s=np.abs(qd).max(),
                acc_filtered_rad_s2=np.abs(qdd).max())


def report_contacts(d, folder):
    d.round(4).to_csv(folder/'contact_search.csv', index=False)
    rows = []
    for group, r in d.groupby('group', sort=False):
        r = r.sort_values('torque_Nm', ascending=False)
        rows.append(dict(group=group, recordings=len(r), median=r.torque_Nm.median(),
                         second_largest=r.torque_Nm.iloc[1] if len(r) > 1 else np.nan,
                         largest=r.torque_Nm.iloc[0], recording=r.recording.iloc[0], time_s=r.time_s.iloc[0],
                         acc_above_4=(r.acc_filtered_rad_s2 > MAX_ACC).sum(), largest_acc=r.acc_filtered_rad_s2.max()))
    print(pd.DataFrame(rows).round(2).to_string(index=False))


def main():
    processes = int(os.environ.get('JOBS', max(1, (os.cpu_count() or 2) - 2)))
    with Pool(processes) as pool:
        motions = planned_motions()
        complete = {'calibration', 'training', 'session'} <= {m['stage'] for m in motions}
        folder = ROOT/'results/tables' if complete and surfaces else ROOT/'rerun'
        folder.mkdir(exist_ok=True)
        print(f"\n1  {len(motions)} motions against the limits of Appendix C.1, surfaces {'on' if surfaces else 'off'}")
        report_motions(pd.DataFrame(pool.map(check_motion, motions, chunksize=1)), folder)

        files = [f for folder in ('ablation_session', 'calibration', 'training')
                 for f in sorted((DATA_DIR/folder).glob('*.csv.xz'))]
        print(f'\n2  Torque that the model does not explain in {len(files)} recordings (N.m)')
        report_contacts(pd.DataFrame(pool.map(unexplained_torque, files, chunksize=1)), folder)
    print(f'\nsaved: safety_check.csv and contact_search.csv in {folder.relative_to(ROOT)}/')


if __name__ == '__main__':
    main()
