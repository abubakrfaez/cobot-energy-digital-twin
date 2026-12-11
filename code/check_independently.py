"""
Second check of the main results, written from scratch.

This script shares no code with the other scripts of the repository. It needs only
numpy and the Python standard library, not Pinocchio, PyTorch, scikit-learn, SciPy
or pandas. The methods are different where that is possible:

  joint torques   own rigid-body model, read from the URDF file. The forces of all
                  bodies are projected on the joint axes. The other scripts use the
                  recursive Newton-Euler algorithm of Pinocchio.
  calibration     the torque is linear in the masses and the friction coefficients, so
                  the fit is a linear least-squares problem with bounds and has one
                  optimum. It is solved with the normal equations and an active set. The
                  other script uses an iterative trust-region method.
  network         weights and scaler are read from the files byte by byte and evaluated
                  with numpy.
  T6 recordings   each recording is compared with all 60 plans by the distance between
                  the two joint paths, without time stamps or file names.

Parts 2 and 3 need the raw recordings of the two archives, either extracted as
described in data/README.md or as .tar files in the folder given as argument. They are
skipped without them. The other parts use files of this repository.

Use   : python code/check_independently.py [folder with the two .tar archives]
Writes: results/tables/independent_check.csv. A run without the archives writes into
        rerun/, so that the published table stays complete
Time  : one minute, with the archives two to five minutes
"""
import csv
import io
import json
import lzma
import os
import pickle
import sys
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT

P_IDLE = 32.6                                   # W
GRAVITY = np.array([0, 0, -9.81])               # m/s2
MODELS = ('greedy', 'white', 'full')            # time-only, white-box and full grey-box model
COMPARISONS = []


def report(part, quantity, published, found, allowed):
    """Compare published values with the values found here, print the largest difference."""
    published = np.asarray(published, float)
    difference = float(np.max(np.abs(published - np.asarray(found, float))))
    agrees = difference <= allowed
    COMPARISONS.append(dict(part=part, quantity=quantity, values=published.size,
                            largest_difference=f'{difference:.3g}', allowed=f'{allowed:g}',
                            agrees='yes' if agrees else 'NO'))
    print(f"  {'ok ' if agrees else 'NO '} {quantity}: {published.size} values, "
          f"largest difference {difference:.3g} (allowed {allowed:g})", flush=True)


def table(path):
    """Rows of a CSV file as dictionaries."""
    with open(ROOT/path, newline='') as f:
        return list(csv.DictReader(f))


# ============================================================ rigid-body model

def rotation(rpy):
    """Rotation matrix from the roll, pitch and yaw angles of a URDF file."""
    roll, pitch, yaw = vector(rpy)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
                     [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
                     [-sp, cp*sr, cp*cr]])


def vector(text):
    return np.array([float(v) for v in text.split()])


class Arm:
    """The seven arm joints. Each body is stored in the frame of the arm joint that carries it."""

    def __init__(self, urdf):
        root = ET.parse(urdf).getroot()
        self.links = {link.get('name'): link for link in root.findall('link')}
        self.joints = {}                        # name of a link -> joints that start there
        for joint in root.findall('joint'):
            origin = joint.find('origin')
            self.joints.setdefault(joint.find('parent').get('link'), []).append(
                (joint.get('name'), joint.get('type'), joint.find('child').get('link'),
                 rotation(origin.get('rpy', '0 0 0')), vector(origin.get('xyz', '0 0 0'))))

        self.joint_rotation, self.joint_position = [], []
        self.fixed = [[] for _ in range(7)]     # bodies that are rigidly fixed to the arm link
        self.loose = [[] for _ in range(7)]     # bodies behind a gripper joint
        self.collect('world', -1, np.eye(3), np.zeros(3), False)

        # Bodies fixed to one arm link act as one body. Its mass is the calibrated quantity.
        self.mass, self.centre, self.inertia = np.zeros(7), [], []
        for k, bodies in enumerate(self.fixed):
            mass = sum(m for m, _, _ in bodies)
            centre = sum(m*c for m, c, _ in bodies)/mass
            inertia = np.zeros((3, 3))
            for m, c, I in bodies:
                d = c - centre
                inertia += I + m*(d @ d*np.eye(3) - np.outer(d, d))
            self.mass[k] = mass
            self.centre.append(centre)
            self.inertia.append(inertia)

    def body(self, link, R, p):
        """Mass, centre and inertia of a link, None for a link without mass."""
        inertial = self.links[link].find('inertial')
        if inertial is None:
            return None
        origin, inertia = inertial.find('origin'), inertial.find('inertia')
        xx, yy, zz, xy, xz, yz = [float(inertia.get('i' + a)) for a in ('xx', 'yy', 'zz', 'xy', 'xz', 'yz')]
        matrix = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        R_body = R @ rotation(origin.get('rpy') or '0 0 0')
        mass = float(inertial.find('mass').get('value'))
        return mass, p + R @ vector(origin.get('xyz')), R_body @ matrix @ R_body.T

    def collect(self, link, k, R, p, loose):
        """Walk from the base to the gripper. k is the number of the arm joint, from 0."""
        body = self.body(link, R, p) if k >= 0 else None
        if body:
            (self.loose if loose else self.fixed)[k].append(body)
        for name, kind, child, R_joint, p_joint in self.joints.get(link, []):
            if name.startswith('gen3_joint_'):
                self.joint_rotation.append(R @ R_joint)
                self.joint_position.append(p + R @ p_joint)
                self.collect(child, k + 1, np.eye(3), np.zeros(3), False)
            else:                               # a fixed joint, or a gripper joint that stays at zero
                self.collect(child, k, R @ R_joint, p + R @ p_joint, loose or kind != 'fixed')

    def torque_parts(self, q, qd, qdd):
        """
        Joint torque = Y @ masses + rest, without friction.
        q, qd and qdd have the shape (N, 7). Returns Y (N, 7, 7) and rest (N, 7).
        """
        N = len(q)
        R, p = np.broadcast_to(np.eye(3), (N, 3, 3)), np.zeros((N, 3))
        omega, alpha, acc = np.zeros((N, 3)), np.zeros((N, 3)), np.zeros((N, 3))
        axes, origins = [], []
        Y, rest = np.zeros((N, 7, 7)), np.zeros((N, 7))
        for k in range(7):
            # motion of joint frame k
            step = R @ self.joint_position[k]
            acc = acc + np.cross(alpha, step) + np.cross(omega, np.cross(omega, step))
            p = p + step
            turn = np.zeros((N, 3, 3))
            turn[:, 0, 0] = turn[:, 1, 1] = np.cos(q[:, k])
            turn[:, 1, 0] = np.sin(q[:, k])
            turn[:, 0, 1] = -turn[:, 1, 0]
            turn[:, 2, 2] = 1
            R = R @ self.joint_rotation[k] @ turn
            z = R[:, :, 2]
            alpha = alpha + z*qdd[:, k:k+1] + np.cross(omega, z*qd[:, k:k+1])
            omega = omega + z*qd[:, k:k+1]
            axes.append(z)
            origins.append(p)

            # force and moment of each body, projected on the axes of the joints before it
            for mass, centre, inertia in [(None, self.centre[k], self.inertia[k])] + self.loose[k]:
                r = R @ centre
                force = acc + np.cross(alpha, r) + np.cross(omega, np.cross(omega, r)) - GRAVITY
                I = R @ inertia @ R.transpose(0, 2, 1)
                momentum = (I @ omega[:, :, None])[:, :, 0]
                moment = (I @ alpha[:, :, None])[:, :, 0] + np.cross(omega, momentum)
                for j in range(k + 1):
                    per_kg = (axes[j]*np.cross(p + r - origins[j], force)).sum(axis=1)
                    if mass is None:
                        Y[:, j, k] = per_kg
                    else:
                        rest[:, j] += mass*per_kg
                    rest[:, j] += (axes[j]*moment).sum(axis=1)
        return Y, rest


ARM = Arm(ROOT/'models/gen3_2f85.urdf')
_calibration = json.load(open(ROOT/'models/calibration/calib_pinocchio_20pct.json'))['arrays']
MASS, FV, FC = [np.array(_calibration[key]) for key in ('mass', 'Fv', 'Fc')]


def torque(q, qd, qdd, mass=MASS, viscous=FV, coulomb=FC):
    """Joint torque with friction, by default with the calibrated parameters."""
    Y, rest = ARM.torque_parts(q, qd, qdd)
    return Y @ mass + rest + viscous*qd + coulomb*np.sign(qd)


def torque_without_friction(q, qd, qdd):
    return torque(q, qd, qdd, MASS, 0*FV, 0*FC)


# ============================================================ signals

def area(y, x):
    """Trapezoidal integral along the first axis."""
    mean = (y[1:] + y[:-1])/2
    return (np.diff(x)*mean.T).T.sum(axis=0)


def lowpass(x, rate, cutoff=5.0):
    """Third-order Butterworth low-pass filter, forwards and backwards, so without delay."""
    u = 4*np.tan(np.pi*min(max(cutoff/(rate/2), 1e-4), 0.99)/2)
    poles = u*np.array([-1, -0.5 + 0.75**0.5*1j, -0.5 - 0.75**0.5*1j])
    a = np.real(np.poly((4 + poles)/(4 - poles)))
    b = np.array([1., 3, 3, 1])*a.sum()/8
    # state of the filter after a long constant input of one
    s3 = b[3] - a[3]
    s2 = b[2] - a[2] + s3
    s1 = b[1] - a[1] + s2

    def run(v):
        z1, z2, z3 = s1*v[0], s2*v[0], s3*v[0]
        out = np.empty_like(v)
        for n in range(len(v)):
            out[n] = b[0]*v[n] + z1
            z1 = b[1]*v[n] - a[1]*out[n] + z2
            z2 = b[2]*v[n] - a[2]*out[n] + z3
            z3 = b[3]*v[n] - a[3]*out[n]
        return out

    # 12 samples are added at both ends, mirrored through the end point
    extended = np.concatenate([2*x[0] - x[12:0:-1], x, 2*x[-1] - x[-2:-14:-1]])
    return run(run(extended)[::-1])[::-1][12:-12]


def read_csv(content):
    """Array from the content of a .csv.xz file."""
    return np.loadtxt(io.StringIO(lzma.decompress(content).decode()), delimiter=',', skiprows=1)


def features(t, q, qd, qdd):
    """Mechanical energy and the 52 inputs of the network for one motion."""
    tau = torque(q, qd, qdd)
    power = np.abs(tau*qd)
    work, distance, duration = area(power, t), area(np.abs(qd), t), t[-1] - t[0]
    values = []
    for j in range(7):
        speed, acc = np.abs(qd[:, j]), np.abs(qdd[:, j])
        values += [speed.mean(), speed.max(), acc.mean(), acc.max(),
                   distance[j], np.abs(tau[:, j]).mean(), work[j]]
    return float(area(power.sum(axis=1), t)), np.array(values + [duration, work.sum(), distance.sum()])


# ============================================================ network files

class Storage:
    """Stands in for the classes of PyTorch and scikit-learn that are named in the files."""

    def __init__(self, *args):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state)


class Names(dict):
    """Stands in for OrderedDict. A plain dict would not accept the attributes in the file."""


def load_weights(path):
    """Weights of a PyTorch file, read without PyTorch."""
    archive = zipfile.ZipFile(path)
    base = next(n for n in archive.namelist() if n.endswith('/data.pkl'))[:-len('data.pkl')]

    def tensor(numbers, offset, size, stride, *rest):
        index = [offset + sum(i*s for i, s in zip(position, stride)) for position in np.ndindex(*size)]
        return numbers[index].reshape(size)

    class Reader(pickle.Unpickler):
        def persistent_load(self, entry):
            return np.frombuffer(archive.read(f'{base}data/{entry[2]}'), dtype=np.float32)

        def find_class(self, module, name):
            return {'_rebuild_tensor_v2': tensor, 'OrderedDict': Names}.get(name, Storage)

    return Reader(io.BytesIO(archive.read(base + 'data.pkl'))).load()


def load_scaler(path):
    """Mean and scale of the 52 inputs, read without scikit-learn."""

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            return super().find_class(module, name) if module.split('.')[0] == 'numpy' else Storage

    with open(path, 'rb') as f:
        scaler = Reader(f).load()
    return scaler.mean_, scaler.scale_


_weights = load_weights(ROOT/'models/nn_weights_FINAL.pt')
_numbers = sorted({int(name.split('.')[1]) for name in _weights})
LAYERS = [(_weights[f'net.{n}.weight'].astype(float), _weights[f'net.{n}.bias'].astype(float)) for n in _numbers]
MEAN, SCALE = load_scaler(ROOT/'models/nn_scaler_FINAL.pkl')


def network(inputs):
    """Predicted residual energy in J."""
    x = (np.asarray(inputs, float) - MEAN)/SCALE
    for k, (weight, bias) in enumerate(LAYERS):
        x = weight @ x + bias
        if k < len(LAYERS) - 1:
            x = np.maximum(x, 0)
    return float(x[0])


# ============================================================ 1  rigid-body model

def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def calibration_signals(content):
    """Filtered position, velocity, acceleration and torque of a calibration recording."""
    d = read_csv(content)
    t = d[:, 0]
    dt = np.median(np.diff(t))
    qd = lowpass(d[:, 8:15], 1/dt)
    tau = -lowpass(d[:, 15:22], 1/dt)           # the robot uses the opposite sign
    qdd = lowpass(np.gradient(qd, dt, axis=0), 1/dt)
    cut = int(round(2.0/dt))                    # two seconds at both ends are left out
    keep = np.arange(cut, len(t) - cut, 10)
    return d[keep, 1:8], qd[keep], qdd[keep], tau[keep]


def kinetic_energy(q, qd):
    """Energy from the mass matrix. Its columns are the torques of a unit acceleration."""
    q = np.atleast_2d(q)
    at_rest = torque_without_friction(q, 0*q, 0*q)
    M = [(torque_without_friction(q, 0*q, unit[None]) - at_rest)[0] for unit in np.eye(7)]
    return qd @ np.array(M) @ qd/2


def part_1():
    print('\n1  Rigid-body model: energy balance and held-out recording')
    rng = np.random.default_rng(1)
    t = np.linspace(0, 4, 8001)
    freq = rng.uniform(0.5, 2, (3, 7))
    size = rng.uniform(-0.5, 0.5, (3, 7))
    phase = rng.uniform(0, 6, (3, 7))
    angle = t[:, None, None]*freq + phase
    q = (size*np.sin(angle)).sum(axis=1)
    qd = (size*freq*np.cos(angle)).sum(axis=1)
    qdd = (-size*freq**2*np.sin(angle)).sum(axis=1)
    work = area((torque_without_friction(q, qd, qdd)*qd).sum(axis=1), t)

    # potential energy: work against gravity on a straight line between the first and the last posture
    s = np.linspace(0, 1, 4001)
    line = q[0] + s[:, None]*(q[-1] - q[0])
    potential = area((torque_without_friction(line, 0*line, 0*line)*(q[-1] - q[0])).sum(axis=1), s)
    change = kinetic_energy(q[-1], qd[-1]) - kinetic_energy(q[0], qd[0]) + potential
    report(1, 'work of the joint torques against the change of kinetic and potential energy (J)', change, work, 1e-4)

    published = json.load(open(ROOT/'results/tables/calibration_validation.json'))
    q, qd, qdd, tau = calibration_signals((ROOT/'data/calibration/validation_traj.csv.xz').read_bytes())
    before = torque(q, qd, qdd, ARM.mass, 0*FV, 0*FC) - tau
    after = torque(q, qd, qdd) - tau
    report(1, 'torque RMSE before and after calibration, overall and per joint (N.m)',
           [published['rmse_baseline'], published['rmse_calibrated']]
           + published['per_joint_baseline'] + published['per_joint_calibrated'],
           [rms(before), rms(after)] + [rms(e[:, j]) for e in (before, after) for j in range(7)], 1e-9)


# ============================================================ 2  calibration

def recordings(kind, leave_out=None):
    """
    Name and content of the raw recordings: the extracted files in data/, else the files
    in the .tar archive, else an empty list.
    """
    files = sorted((ROOT/'data'/kind).glob('*.csv.xz'))
    found = [(f.name[:-7], f.read_bytes()) for f in files if f.name[:-7] != leave_out]
    if found:
        return found
    archive = ARCHIVES/f'{kind}_recordings_raw.tar'
    if not archive.exists():
        print(f'   skipped, data/{kind}/ is not extracted and {archive} does not exist')
        return []
    with tarfile.open(archive) as tar:
        for member in tar:
            name = Path(member.name).name
            if name.endswith('.csv.xz') and name[:-7] != leave_out:
                found.append((name[:-7], tar.extractfile(member).read()))
    return sorted(found)


def normal_equations(recording):
    """Sums of one recording for the least-squares problem in 7 masses and 14 friction coefficients."""
    q, qd, qdd, tau = calibration_signals(recording[1])
    Y, rest = ARM.torque_parts(q, qd, qdd)
    H, g, c = np.zeros((21, 21)), np.zeros(21), 0.0
    for j in range(7):
        A = np.zeros((len(q), 21))
        A[:, :7] = Y[:, j]
        A[:, 7 + j] = qd[:, j]
        A[:, 14 + j] = np.sign(qd[:, j])
        y = tau[:, j] - rest[:, j]
        H += A.T @ A
        g += A.T @ y
        c += y @ y
    return H, g, c, len(q)


def bounded_fit(H, g, low, high):
    """
    Minimum of x'Hx/2 - g'x with low <= x <= high. Ends when the optimality conditions hold.
    Returns x and the state of each value: -1 at the lower bound, 1 at the upper bound, 0 free.
    """
    state = np.zeros(len(g), int)
    for _ in range(200):
        free = state == 0
        x = np.where(state < 0, low, np.where(state > 0, high, 0.0))
        x[free] = np.linalg.solve(H[np.ix_(free, free)], g[free] - H[np.ix_(free, ~free)] @ x[~free])
        too_low, too_high = free & (x < low), free & (x > high)
        if too_low.any() or too_high.any():
            state[too_low], state[too_high] = -1, 1
            continue
        slope = H @ x - g
        wrong = ((state < 0) & (slope < 0)) | ((state > 0) & (slope > 0))
        if not wrong.any():
            return x, state
        state[np.argmax(np.where(wrong, np.abs(slope), 0))] = 0
    raise RuntimeError('no optimum found')


def part_2(pool):
    print('\n2  Calibration solved as a linear problem with bounds (29 raw recordings)')
    raw = recordings('calibration', leave_out='validation_traj')
    if not raw:
        return
    sums = pool.map(normal_equations, raw, chunksize=1)
    H, g, c, samples = [sum(column) for column in zip(*sums)]
    print(f'   {len(sums)} recordings, {samples} samples')
    for bound in (10, 15, 20, 30):
        published = json.load(open(ROOT/f'models/calibration/calib_pinocchio_{bound}pct.json'))
        low = np.r_[(1 - bound/100)*ARM.mass, np.zeros(14)]
        high = np.r_[(1 + bound/100)*ARM.mass, np.full(14, 5.0)]
        x, state = bounded_fit(H, g, low, high)
        rmse = np.sqrt((x @ H @ x - 2*g @ x + c)/(7*samples))
        arrays = published['arrays']
        report(2, f'bound {bound} %: 7 masses (kg) and 14 friction coefficients',
               arrays['mass'] + arrays['Fv'] + arrays['Fc'], x, 5e-5)
        report(2, f'bound {bound} %: torque RMSE (N.m) and number of masses at the bound',
               [published['rmse_train'], published['masses_hit_bound']], [rmse, np.abs(state[:7]).sum()], 1e-6)


# ============================================================ 3  training data

def training_row(recording):
    """The 52 inputs, the two energies and the residual of one training recording."""
    name, content = recording
    d = read_csv(content)[::20]
    t = d[:, 0]
    dt = np.median(np.diff(t))
    q = lowpass(d[:, 3:45:6], 1/dt)
    qd = lowpass(d[:, 4:45:6], 1/dt)
    qdd = lowpass(np.gradient(qd, t, axis=0), 1/dt)
    cut = int(round(1.0/dt))                    # one second at both ends is left out
    c = slice(cut, len(t) - cut)
    mechanical, inputs = features(t[c], q[c], qd[c], qdd[c])
    electrical = float(area(d[c, 1]*d[c, 2] - P_IDLE, t[c]))
    return name, np.r_[inputs, mechanical, electrical, electrical - mechanical]


def part_3(pool):
    print('\n3  Training data set from the raw recordings')
    raw = recordings('training')
    if not raw:
        return
    published = table('data/processed/training_dataset_full.csv')
    columns = [key for key in published[0] if key not in ('trajectory', 'group')]
    rows = dict(pool.map(training_row, raw, chunksize=4))
    if set(rows) != {row['trajectory'] for row in published}:
        sys.exit('The recordings are not those of the data set')
    A = np.array([[float(row[key]) for key in columns] for row in published])
    B = np.array([rows[row['trajectory']] for row in published])
    size = np.abs(A).mean(axis=0)
    report(3, f'{len(A)} recordings x {len(columns)} columns, difference relative to the column mean',
           A/size, B/size, 1e-8)
    report(3, 'residual of each recording (J)', A[:, -1], B[:, -1], 1e-6)


# ============================================================ 4  predictions

def plan_name(plan):
    """Name that the session script gives to a plan."""
    return '_'.join([plan['task'].split('_')[0], plan['pool'],
                     '+'.join(plan['models_selecting']), '+'.join(plan['kinds_selecting'])])


def planned_motion(plan):
    """Planned motion on an even time grid, with filtered velocity and acceleration."""
    t, q = np.array(plan['t']), np.array(plan['q'])
    samples = max(int(round((t[-1] - t[0])/np.median(np.diff(t)))) + 1, 32)
    grid = np.linspace(t[0], t[-1], samples)
    q = np.column_stack([np.interp(grid, t, q[:, j]) for j in range(7)])
    dt = grid[1] - grid[0]
    qd = lowpass(np.gradient(q, dt, axis=0), 1/dt)
    return grid, q, qd, lowpass(np.gradient(qd, dt, axis=0), 1/dt)


def part_4(plans):
    print('\n4  Predictions of the 60 selected plans')
    predictions = []
    for plan in plans:
        t, q, qd, qdd = planned_motion(plan)
        mechanical, inputs = features(t, q, qd, qdd)
        idle = P_IDLE*(t[-1] - t[0])
        predictions.append([idle, idle + mechanical, idle + mechanical + max(network(inputs), 0)])
    predictions = np.array(predictions)
    report(4, 'time-only, white-box and full prediction stored with the plans (J)',
           [[plan[f'score_{model}'] for model in MODELS] for plan in plans], predictions, 1e-3)

    manifest = table('data/ablation_session/ablation_predictions_manifest.csv')
    order = sorted(range(len(plans)), key=lambda i: (plans[i]['pool'] != 'fixed', plans[i]['task']))
    report(4, 'the same predictions in the manifest written before the session (J)',
           [[float(row[f'pred_{model}_J']) for model in MODELS] for row in manifest], predictions[order], 1e-3)
    report(4, 'rows of the manifest with the name of the plan', len(manifest),
           sum(row['name'] == plan_name(plans[i]) for row, i in zip(manifest, order)), 0)
    return predictions


# ============================================================ 5  measurements

def measure(file, plans):
    """Energy, duration, idle power and the nearest plan of one recording of the session."""
    d = read_csv(file.read_bytes())
    t, power, q, qd = d[:, 0], d[:, 1]*d[:, 2], d[:, 3:45:6], d[:, 4:45:6]
    fastest = np.abs(qd).max(axis=1)
    rest = fastest <= 0.02                      # rad/s
    moving = np.flatnonzero(~rest)
    motion = slice(moving[0], moving[-1] + 1)

    # Distance between the recorded and a planned path: the nearest recorded point for every
    # fourth planned point, then the largest of these distances.
    path = np.unwrap(q[motion][::20], axis=0)
    distance = []
    for plan in plans:
        points = np.array(plan['q'])[::4]
        points = points + 2*np.pi*np.round((path[0] - points[0])/(2*np.pi))
        distance.append(max(np.abs(path - point).max(axis=1).min() for point in points))
    nearest = np.argsort(distance)

    rate = 1/np.median(np.diff(t[::20]))
    name = file.name.split('_ABL_')[0]
    task, pool, models = name.split('_')[:3]
    return SimpleNamespace(
        name=name, task=task, pool=pool, models=models.split('+'), kind='best' if 'best' in name else 'worst',
        energy=float(area(power[motion], t[motion])), duration=t[motion][-1] - t[motion][0],
        idle=float(np.median(power[rest])), temperature=float(d[rest][:, 8:45:6].mean()),
        speed=float(np.abs(lowpass(qd[::20], rate)).max()),
        plan=int(nearest[0]), distance=distance[nearest[0]], second=distance[nearest[1]])


def part_5(plans):
    print('\n5  Measurements of the 41 recordings and the plan that each one contains')
    runs = [measure(f, plans) for f in sorted((ROOT/'data/ablation_session').glob('*.csv.xz'))]
    rows = {row['stem']: row for row in table('results/tables/per_trajectory.csv')}
    published = [[float(rows[run.name][key]) for key in ('E_meas', 'dur', 'P_idle', 'temp')] for run in runs]
    published = np.array(published)
    report(5, 'measured energy (J)', published[:, 0], [run.energy for run in runs], 1e-6)
    report(5, 'duration (s), idle power (W) and motor temperature', published[:, 1:],
           [[run.duration, run.idle, run.temperature] for run in runs], 1e-6)
    report(5, 'recordings whose nearest plan has the name of the file', len(runs),
           sum(plan_name(plans[run.plan]) == run.name for run in runs), 0)
    t6 = {row['name']: int(row['manifest_index']) for row in table('results/tables/t6_identification.csv')}
    report(5, 'the ten T6 recordings: index of the plan', list(t6.values()),
           [next(run.plan for run in runs if run.name == name) for name in t6], 0)
    print(f'      distance to the nearest plan {min(run.distance for run in runs):.3f} to '
          f'{max(run.distance for run in runs):.3f} rad, '
          f'to the second {min(run.second for run in runs):.3f} rad or more')
    return runs


# ============================================================ 6  numbers of Chapter 4

def printed(section, quantity, text, found, unit=None):
    """
    Compare numbers printed in the text with the values found here. unit is the size of the
    last printed digit, None for a count. A rounded number may be half a unit away.
    """
    text, found = np.atleast_1d(text).astype(float), np.atleast_1d(found).astype(float)
    if unit is None:
        report(6, f'Section {section}, {quantity}', text, found, 0)
    else:
        report(6, f'Section {section}, {quantity}', text/unit, found/unit, 0.5 + 1e-9)


def part_6(runs, predictions):
    print('\n6  Numbers of Chapter 4, from the values found in parts 4 and 5')
    for run in runs:
        run.predicted = dict(zip(MODELS, predictions[run.plan]))

    def select(pool, model=None, task=None, kind=None):
        return [run for run in runs if run.pool == pool and (model is None or model in run.models)
                and task in (None, run.task) and kind in (None, run.kind)]

    def mean_energy(chosen):
        return np.mean([run.energy for run in chosen])

    tasks = sorted({run.task for run in runs})
    error, gap, spread = {}, {}, {}
    ordered, pairs = 0, set()
    for pool, models in (('fixed', ('white', 'full')), ('free', MODELS)):
        for model in models:
            chosen = select(pool, model)
            error[pool, model] = np.mean([100*abs(r.energy - r.predicted[model])/r.energy for r in chosen])
            gaps = []
            for task in tasks:
                best, worst = select(pool, model, task, 'best'), select(pool, model, task, 'worst')
                gaps.append(mean_energy(worst) - mean_energy(best))
                ordered += gaps[-1] > 0
                pairs.add((tuple(r.name for r in best), tuple(r.name for r in worst)))
            gap[pool, model] = [np.mean(gaps), min(gaps), max(gaps)]
        ranges = [100*(1 - mean_energy(select(pool, None, task, 'best'))/mean_energy(select(pool, None, task, 'worst')))
                  for task in tasks]
        spread[pool] = [np.mean(ranges), min(ranges), max(ranges)]

    printed('4.2', 'pairs ordered correctly', 30, ordered)
    printed('4.2', 'distinct pairs', 22, len(pairs))
    printed('4.2', 'fixed-time gap, white-box: mean, min, max (J)', [71.7, 61.9, 92.2], gap['fixed', 'white'], 0.1)
    printed('4.2', 'free-time gap, white-box: mean, min, max (J)', [619.8, 477, 705], gap['free', 'white'], [0.1, 1, 1])

    order = [('fixed', 'white'), ('fixed', 'full'), ('free', 'white'), ('free', 'full'), ('free', 'greedy')]
    printed('4.3', 'mean absolute error: fixed white-box and full, free white-box, full and time-only (%)',
            [2.7, 3.4, 3.6, 6.7, 13.0], [error[key] for key in order], 0.1)
    over = {model: np.array([r.predicted[model] - r.energy for r in runs]) for model in ('white', 'full')}
    printed('4.3', 'mean over-prediction of white-box and full model (J)', [4.9, 18.6],
            [over['white'].mean(), over['full'].mean()], 0.1)
    printed('4.3', 'runs that are over-predicted', [29, 38], [(over['white'] > 0).sum(), (over['full'] > 0).sum()])
    both = [r for r in runs if 'white' in r.models and 'full' in r.models]
    better = [r for r in both if abs(r.predicted['full'] - r.energy) < abs(r.predicted['white'] - r.energy)]
    printed('4.3', 'trajectories improved by the residual, fixed and free', [1, 4, 0, 11],
            [sum(r.pool == pool for r in group) for pool in ('fixed', 'free') for group in (better, both)])

    def idle_share(pool, power=None):
        return np.mean([100*(power or r.idle)*r.duration/r.energy for r in select(pool)])

    printed('4.4', 'idle share, own idle power and 32.6 W, fixed and free (%)', [89.1, 89.8, 81.7, 84.8],
            [idle_share('fixed'), idle_share('free'), idle_share('fixed', P_IDLE), idle_share('free', P_IDLE)], 0.1)
    printed('4.5', 'energy range: fixed mean, min, max, free mean, min, max (%)', [17.9, 13, 20, 77.2, 71, 86],
            spread['fixed'] + spread['free'], [0.1, 1, 1, 0.1, 1, 1])
    white, greedy = [select('free', model, 'T01', 'best')[0] for model in ('white', 'greedy')]
    printed('4.5', 'T1: white-box against time-only (J, s, J, s, %)', [170.0, 4.63, 178.8, 4.42, 4.9],
            [white.energy, white.duration, greedy.energy, greedy.duration, 100*(1 - white.energy/greedy.energy)],
            [0.1, 0.01, 0.1, 0.01, 0.1])

    idle = np.array([r.idle for r in runs])
    excess = np.array([(r.idle - P_IDLE)*r.duration for r in runs])
    measured = np.mean([r.energy - r.idle*r.duration for r in runs])
    predicted = np.mean([r.predicted['white'] - r.predicted['greedy'] for r in runs])
    printed('4.8', 'idle power: min, max, mean (W)', [32.6, 39.3, 35.2], [idle.min(), idle.max(), idle.mean()], 0.1)
    printed('4.8', 'runs with more idle power than 32.6 W', 40, (idle > P_IDLE).sum())
    printed('4.8', 'idle energy above the constant: median, mean, max (J)', [20, 22, 53],
            [np.median(excess), excess.mean(), excess.max()], 1)
    printed('4.8', 'mechanical energy: measured, predicted (J), ratio', [41, 59, 0.69],
            [measured, predicted, measured/predicted], [1, 1, 0.01])


# ============================================================ 7 and 8  speed, idle power

def part_7(plans, runs):
    print('\n7  Speed and acceleration of the session')
    forwards, backwards = [], []
    for plan in plans:
        t, q = np.array(plan['t']), np.array(plan['q'])
        for time, path, out in ((t, q, forwards), (t[-1] - t[::-1], q[::-1], backwards)):
            qd = np.gradient(path, time, axis=0)
            out.append([np.abs(qd).max(), np.abs(np.gradient(qd, time, axis=0)).max()])
    forwards, backwards = np.max(forwards, axis=0), np.max(backwards, axis=0)
    print(f'      60 plans: {forwards[0]:.3f} rad/s and {forwards[1]:.2f} rad/s2. Played backwards: '
          f'{backwards[0]:.3f} rad/s and {backwards[1]:.2f} rad/s2. Limits 1.2 and 4.0')
    print(f'      fastest joint in the 41 recordings after a 5 Hz filter: {max(run.speed for run in runs):.3f} rad/s')
    report(7, 'plans above a limit, forwards and backwards', [0, 0],
           [int((forwards > [1.2, 4.0]).any()), int((backwards > [1.2, 4.0]).any())], 0)


def part_8():
    print('\n8  Idle power')

    def mean_power(file):
        content = (ROOT/'data/idle'/file).read_bytes()
        text = lzma.decompress(content) if file.endswith('.xz') else content
        d = np.loadtxt(io.StringIO(text.decode()), delimiter=',', skiprows=1)
        return float((d[:, 1]*d[:, 2]).mean())

    report(8, 'the constant of 32.6 W against the samples it comes from (W)', P_IDLE,
           mean_power('idle_constant_15_june.csv'), 0.05)
    report(8, 'Table K.1, mean power of idle_close, idle_mid and idle_open (W)', [33.52, 31.90, 32.94],
           [mean_power(f'idle_{name}.csv.xz') for name in ('close', 'mid', 'open')], 0.005)


def main():
    plans = json.load(open(ROOT/'data/candidates/lab_trajectories_ABLATION_V3.json'))['trajectories']
    part_1()
    with Pool(int(os.environ.get('JOBS', max(1, (os.cpu_count() or 2)//2)))) as pool:
        part_2(pool)
        part_3(pool)
    predictions = part_4(plans)
    runs = part_5(plans)
    part_6(runs, predictions)
    part_7(plans, runs)
    part_8()

    complete = {c['part'] for c in COMPARISONS} == set(range(1, 9))
    folder = ROOT/'results/tables' if complete else ROOT/'rerun'
    folder.mkdir(exist_ok=True)
    with open(folder/'independent_check.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COMPARISONS[0])
        writer.writeheader()
        writer.writerows(COMPARISONS)
    disagree = sum(c['agrees'] != 'yes' for c in COMPARISONS)
    values = sum(c['values'] for c in COMPARISONS)
    print(f'\n{len(COMPARISONS)} comparisons, {values} values, {disagree} disagree. '
          f'Saved: {folder.relative_to(ROOT)}/independent_check.csv')
    return disagree


if __name__ == '__main__':
    sys.exit(1 if main() else 0)
