"""
Influence of the two training recordings with a contact (rand1_40, add_batch1_17).

Not part of the dissertation. Two of the 319 training recordings contain a short contact
of the gripper, found by check_safety.py. This script trains the network with and
without them and compares the error of the full grey-box model in Chapter 4.

The split and the settings are those of train.py. The two recordings are only taken out
of their part of the split. The result is the mean over five initialisation seeds,
because single runs differ.

Reads : data/processed/training_dataset_full.csv
        data/candidates/lab_trajectories_ABLATION_V3.json
        results/tables/per_trajectory.csv and t6_identification.csv
Writes: results/tables/contact_recordings_check.json
Time  : less than two minutes
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'code'))
from check_independently import P_IDLE, features, plan_name, planned_motion  # noqa: E402

CONTACT = ['rand1_40', 'add_batch1_17']
SEEDS = [42, 0, 1, 2, 3]

# ------------------------------------------------------------ training data, split as in train.py
data = pd.read_csv(ROOT/'data/processed/training_dataset_full.csv')
data = data[data.Delta >= 2.0].reset_index(drop=True)
inputs = [c for c in data if c not in ('trajectory', 'group', 'E_mech', 'E_total', 'Delta')]
X = data[inputs].values.astype(np.float32)
y = data.Delta.values.astype(np.float32).reshape(-1, 1)
fifth = pd.qcut(data.Delta.values, 5, labels=False, duplicates='drop')
train, rest = train_test_split(np.arange(len(data)), test_size=0.30, random_state=42, stratify=fifth)
val, test = train_test_split(rest, test_size=0.50, random_state=42, stratify=fifth[rest])

for name in CONTACT:
    row = data.index[data.trajectory == name][0]
    batch = data[data.group == data.group[row]]
    part = 'training' if row in train else 'validation' if row in val else 'test'
    print(f'{name}: residual {data.Delta[row]:.1f} J (mean of its batch {batch.Delta.mean():.1f} J), '
          f'in the {part} part')


def fit(train, val, seed):
    """Network and input scaler, trained as in train.py."""
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(X[train])
    x_train, y_train = torch.tensor(scaler.transform(X[train])), torch.tensor(y[train])
    x_val, y_val = torch.tensor(scaler.transform(X[val])), torch.tensor(y[val])
    net = nn.Sequential(nn.Linear(len(inputs), 16), nn.ReLU(), nn.Dropout(0.2),
                        nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1))
    optimiser = torch.optim.Adam(net.parameters(), lr=3e-3)
    mse = nn.MSELoss()
    best, waited, state = np.inf, 0, None
    for _ in range(2000):
        net.train()
        optimiser.zero_grad()
        size = sum(p.abs().sum() for name, p in net.named_parameters() if 'weight' in name)
        (mse(net(x_train), y_train) + 1e-3*size).backward()
        optimiser.step()
        net.eval()
        with torch.no_grad():
            loss = mse(net(x_val), y_val).item()
        if loss < best - 1e-6:
            best, waited = loss, 0
            state = {name: value.clone() for name, value in net.state_dict().items()}
        else:
            waited += 1
            if waited >= 100:
                break
    net.load_state_dict(state)
    return net.eval(), scaler


# ------------------------------------------------------------ plans of Chapter 4 and their measured energy
plans = json.load(open(ROOT/'data/candidates/lab_trajectories_ABLATION_V3.json'))['trajectories']
plan_inputs, white = [], []
for plan in plans:
    t, q, qd, qdd = planned_motion(plan)
    mechanical, values = features(t, q, qd, qdd)
    plan_inputs.append(values)
    white.append(mechanical + P_IDLE*(t[-1] - t[0]))
plan_inputs, white = np.array(plan_inputs, dtype=np.float32), np.array(white)

names = [plan_name(plan) for plan in plans]
t6 = pd.read_csv(ROOT/'results/tables/t6_identification.csv').set_index('name').manifest_index
runs = [(int(t6[row.stem]) if row.stem in t6.index else names.index(row.stem), row.E_meas)
        for row in pd.read_csv(ROOT/'results/tables/per_trajectory.csv').itertuples()]


def error(predicted, pool, model):
    """Mean absolute error (%) over the recordings that the model selected in one pool."""
    errors = [100*abs(predicted[i] - energy)/energy for i, energy in runs
              if plans[i]['pool'] == pool and model in plans[i]['models_selecting']]
    return round(float(np.mean(errors)), 3)


result = dict(white_box_mae_pct={pool: error(white, pool, 'white') for pool in ('fixed', 'free')})
for key, left_out in (('all_319_recordings', []), ('without_the_two', CONTACT)):
    keep = ~data.trajectory.isin(left_out).values
    errors = []
    for seed in SEEDS:
        net, scaler = fit(train[keep[train]], val[keep[val]], seed)
        with torch.no_grad():
            residual = net(torch.tensor(scaler.transform(plan_inputs))).numpy().ravel().astype(float)
        errors.append([error(white + np.maximum(residual, 0), pool, 'full') for pool in ('fixed', 'free')])
    fixed, free = np.mean(errors, axis=0)
    result[key] = dict(full_model_mae_pct=dict(fixed=round(float(fixed), 3), free=round(float(free), 3)),
                       per_seed=np.round(errors, 3).tolist())
    print(f'{key}: mean error of the full model {fixed:.1f} % (fixed time) and {free:.1f} % (free time)')

white_error = result['white_box_mae_pct']
print(f"white-box model without the network: {white_error['fixed']:.1f} % and {white_error['free']:.1f} %")
with open(ROOT/'results/tables/contact_recordings_check.json', 'w') as f:
    json.dump(result, f, indent=1)
print('saved: results/tables/contact_recordings_check.json')
