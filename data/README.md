# Data

All recordings were made in 2026 on one Kinova Gen3 arm (7 joints) with a Robotiq 2F-85 gripper and no other payload. The `.csv.xz` files are normal CSV files with lossless compression. Pandas reads them directly: `pd.read_csv("file.csv.xz")`. To unpack one, use `xz -dk file.csv.xz`.

## What is where

| Folder | Content | Files | Size | Where |
|---|---|---|---|---|
| `calibration/` | Fourier excitation motions for the calibration | 30 | 293 MB | `validation_traj` in the repository, the other 29 in the archive |
| `training/` | random motions for the neural network | 325 | 320 MB | archive |
| `processed/` | data set built from the training recordings | 1 | 0.3 MB | repository |
| `candidates/` | generated candidates and the 60 selected motions | 3 | 9 MB | repository |
| `ablation_session/` | the hardware session of Chapter 4 and the saved predictions | 42 | 37 MB | repository |
| `idle/` | arm at rest, and the samples behind the constant of 32.6 W | 5 | 15 MB | repository |
| `recording_times.csv` | time at which each recording was saved (for `idle_open_8_july` only the day is known) | 1 | | repository |
| `checksums_sha256.txt` | SHA-256 of every data file, also of those in the archives | 1 | | repository |

You need the archives only for the calibration, for building the data set again, and for the complete run of `check_independently.py` and `check_safety.py`. Chapter 4 runs without them.

## Add the raw recordings

Download the archives from the Release page of this repository and extract them in the main folder of the repository:

```bash
tar -xf calibration_recordings_raw.tar
tar -xf training_recordings_raw.tar
sha256sum -c data/checksums_sha256.txt --quiet
```

The last command checks every file. It prints nothing when all files are complete. If you use only one archive, add `--ignore-missing`.

## Recordings with 45 columns (`training/`, `ablation_session/`)

| Column | Unit | Meaning |
|---|---|---|
| `t` | s | time since the start of the recording, clock of the computer |
| `base_voltage` | V | supply voltage of the arm, measured in the base |
| `base_current` | A | supply current of the arm, measured in the base |
| `pos1` to `pos7` | rad | joint position, wrapped to the range -pi to pi |
| `vel1` to `vel7` | rad/s | joint velocity |
| `tau1` to `tau7` | N.m | joint torque, sign convention of the robot |
| `cur1` to `cur7` | A | motor current |
| `volt1` to `volt7` | V | motor voltage |
| `temp1` to `temp7` | °C | motor temperature |

The columns are ordered by joint: `pos1, vel1, tau1, cur1, volt1, temp1, pos2, ...`.

- Electrical power is `base_voltage * base_current`. It covers the whole arm with its electronics.
- The measured torque has the opposite sign of the Pinocchio torque. The scripts use `-tau`.
- Each recording has a short rest before and after the motion. The idle power of a recording comes from these parts, where no joint is faster than 0.02 rad/s.
- The samples are not evenly spaced. The mean rate is 1,950 to 1,990 Hz in `ablation_session/` and 1,980 to 2,140 Hz in `training/`.

## Recordings with 22 columns (`calibration/`)

`t` in s, `q1` to `q7` in rad, `qd1` to `qd7` in rad/s, `tau1` to `tau7` in N.m. Recorded through ROS2 at 1,000 Hz on 12 June 2026.

| Files | Motion | Use |
|---|---|---|
| `calib_traj_1` to `calib_traj_20` | slow, 102 s each | calibration |
| `medium_traj_1` to `medium_traj_7` | medium speed, 32 s each | calibration |
| `fast_traj_1`, `fast_traj_2` | fast, 22 s each | calibration |
| `validation_traj` | slow, 102 s | held out from the calibration |

The archive also holds the planned motions in `calibration/plans/`. The recordings follow them with an RMS difference below 0.004 rad.

## Training recordings (`training/`)

| Files | Number | Date |
|---|---|---|
| `rand1_*` | 50 | 15 June 2026 |
| `rand2_*` | 50 | 15 June 2026 |
| `add_batch1_*` | 50 | 15 June 2026 |
| `add_batch2_*` | 39 | 15 June 2026 |
| `new_F_*` | 4 | 16 June 2026 |
| `new_H_*` | 50 | 16 June 2026 |
| `new_I_*` | 50 | 16 June 2026 |
| `new_J_*` | 32 | 16 June 2026 |

`training/plans/` holds the planned motions of `rand1`, `rand2`, `add_batch1` and `add_batch2`. The recording `rand1_5` belongs to motion 5 in `rand1.json`, counted from 0. The recordings follow the plans with an RMS difference below 0.004 rad. The plans of `new_F`, `new_H`, `new_I` and `new_J` do not exist any more: a later run of their script overwrote them, and each run uses a new random seed. This does not change any result, because the data set uses only the recordings.

Two recordings contain a short contact of the gripper: `rand1_40` with the table, and `add_batch1_17` with the arm itself, where joint 5 springs back with 2.66 rad/s. Both are part of the data set as they are. `code/check_safety.py` finds them, and `code/3_residual_network/contact_recordings_check.py` shows how much they change the results.

## Data set (`processed/training_dataset_full.csv`)

One row per training recording, 325 rows.

| Column | Unit | Meaning |
|---|---|---|
| `trajectory`, `group` | | name of the recording and of its batch |
| `j1_mean_qd`, `j1_max_qd` | rad/s | mean and maximum absolute velocity of joint 1 |
| `j1_mean_qdd`, `j1_max_qdd` | rad/s² | mean and maximum absolute acceleration |
| `j1_dist` | rad | distance travelled by the joint |
| `j1_mean_tau` | N.m | mean absolute torque of the calibrated model |
| `j1_work` | J | integral of absolute torque times velocity |
| ... | | the same seven values for joints 2 to 7 |
| `duration` | s | duration of the motion |
| `E_mech_total`, `E_mech` | J | mechanical energy of the calibrated model, all joints. Both columns hold the same value |
| `total_dist` | rad | distance travelled by all joints |
| `E_total` | J | measured electrical energy **after** subtracting 32.6 W times the duration |
| `Delta` | J | target of the network, `E_total - E_mech` |

The network uses the 52 columns from `j1_mean_qd` to `total_dist`. Six rows with `Delta` below 2 J are removed before training, which leaves 319.

## Candidates (`candidates/`)

`candidates_all_ABLATION_V3.csv` has the predictions for every candidate.

| Column | Meaning |
|---|---|
| `task`, `pool` | task and pool (`fixed` or `free`) |
| `idx` | position in the ranking of the white-box model, from 0 |
| `s_mean` | mean slow-down factor of the segments |
| `duration` | duration in s |
| `E_mech`, `Delta_pred`, `E_idle_pred` | the three predicted parts in J |
| `score_greedy`, `score_white`, `score_full` | predicted energy of the three models in J |

The file lists each candidate of the free pools twice. 6,000 rows have no scores and the total in `E_total_pred`. The scripts use the 12,000 rows with scores.

`lab_trajectories_ABLATION_V3.json` holds the 60 selected motions: times `t`, joint positions `q` in rad, the predicted parts, the models that selected the motion (`models_selecting`) and whether it was a best or a worst choice (`kinds_selecting`).

`tasks_summary_ABLATION_V3.csv` has the fixed duration and the size of the pools for each task.

## Hardware session (`ablation_session/`)

`ablation_predictions_manifest.csv` holds the predictions of the three models for the 60 motions. The session script wrote it on 31 July 2026 at 12:20:06, before the first recording was saved at 12:20:31. All times are in `recording_times.csv`.

The name of a recording gives the task, the pool, the models that selected the motion and the kind of choice:

```
T01_free_full+greedy_full_best+greedy_best_ABL_free.csv.xz
```

This is task T01 in the free pool. The full model and the time-only model both chose this motion as their best.

19 of the 29 recordings of task T11 were lost because motions with equal names overwrote each other. `code/5_analysis/02_identify_t6_recordings.py` finds out which motion each remaining file contains (Appendix L).

## Idle power (`idle/`)

Columns: time `t_s` in s, voltage `V`, current `I` in A, power `P_W` in W, and `max_qd`, the highest joint speed in rad/s.

| File | Recorded | Duration | Mean power | Use in the dissertation |
|---|---|---|---|---|
| `idle_close` | 8 July 2026, end of the session | 300 s | 33.52 W | Table K.1, row "Closed" |
| `idle_mid` | 15 July 2026, middle of the session | 120 s | 31.90 W | Table K.1, row "Half open" |
| `idle_open` | 15 July 2026, start of the session | 300 s | 32.94 W | Table K.1, row "Open" |
| `idle_open_8_july` | 8 July 2026, start of the session | 300 s | 31.82 W | none |
| `idle_constant_15_june` | 15 June 2026, first 2,000 samples of a slow motion | 1 s | 32.64 W | the constant of 32.6 W |

The names `open`, `mid` and `close` stand for the start, the middle and the end of a laboratory session. The state of the gripper was not recorded.
