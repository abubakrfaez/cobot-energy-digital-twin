# Energy digital twin of a Kinova Gen3 arm

Code, data and results of the MSc dissertation

**A Calibrated Grey-Box Offline Digital Twin for Energy-Optimal Trajectory Selection: On the Sufficiency of Physical Modelling for a Lightweight Collaborative Manipulator**

Author: Abubakr Al-Ghurazi, MSc Robotics and Autonomous Systems, Aston University, Birmingham, 2026  
Supervisor: Dr Abdullah Alhusin Alkhdur  
Dissertation: [PDF](dissertation/Al-Ghurazi_2026_MSc_dissertation.pdf)

## The question

Can a model predict the energy of a robot motion before the robot moves, and is the prediction good enough to choose the motion that uses less energy?

The model adds three parts:

```
E_total = E_mech + Delta_NN + P_idle * t
```

| Part | Meaning | Where it comes from |
|---|---|---|
| `E_mech` | mechanical energy of the motion | rigid-body model in Pinocchio, calibrated on 29 recordings |
| `Delta_NN` | energy that the rigid-body model misses | small neural network (52-16-8-1), trained on 319 recordings |
| `P_idle*t` | standby energy of the arm (electronics and unloaded motors) | 32.6 W times the duration |

For six tasks, 1,000 candidate motions were generated with equal durations (fixed-time pool) and 1,000 with free durations (free-time pool). Three versions of the model ranked the candidates. The best and the worst choices were then executed on the real arm: 60 motions, of which 41 recordings remain. All predictions were saved before the first motion.

![Structure of the study](results/figures/figure_05_ablation_design.png)

## Results

Mean absolute error of the predicted energy, compared with the measurement:

| Model | Fixed-time pool | Free-time pool |
|---|---|---|
| Time only: `P_idle * t` | not defined | 13.0 % |
| White-box: `E_mech + P_idle * t` | **2.7 %** | **3.6 %** |
| Full grey-box: `E_mech + Delta_NN + P_idle * t` | 3.4 % | 6.7 % |

- The calibrated physical model is the most accurate. The neural network makes the prediction worse in both pools. This is a negative result and it is reported as one.
- Every model ordered its best and worst choices correctly, in 30 of 30 pairs (22 different pairs, because the models often agreed).
- The standby power makes up 80 to 90 % of the energy, also while the arm moves. In the free-time pool the energy therefore follows the duration (r = 0.999).
- With equal durations, the worst choice and the best choice differ by 17.9 % on average. Compared with a median candidate, the predicted saving is about 7 %.

![Prediction error of each model](results/figures/figure_06_prediction_mae.png)

## Reproduce the results

You need Python 3.10 and about 1 GB of free memory. You do not need a robot. Everything was tested on Ubuntu 22.04. Download or clone the repository and run these commands in its main folder:

```bash
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python code/reproduce_chapter4.py
```

The last command takes about two minutes. It computes the results of Chapter 4 and Appendices J to M from the recordings in this repository, draws Figures 4 to 12, and compares 888 numbers with the text of the dissertation. 887 agree. The last one is a misprint of 0.1 J in Table G.2.

## Repository

```
code/
  1_calibration/           record, calibrate and validate the rigid-body model   Section 3.4
  2_training_data/         plan and record motions, build the data set           Section 3.5
  3_residual_network/      train and check the neural network                    Section 3.6
  4_generate_and_select/   generate and rank candidates, run the arm             Section 3.7
  5_analysis/              analyse the recordings, tables and figures            Chapter 4
  reproduce_chapter4.py              runs 5_analysis and the comparison
  verify_dissertation_numbers.py     compares the results with the dissertation
  check_independently.py             repeats the main results with a second program
  check_safety.py                    checks all motions against the safety limits
data/           recordings, data set and candidates, see data/README.md
models/         robot description, calibrated parameters, network weights
results/        published tables and figures
docs/           origin of every script, safety checks, known differences from the text
dissertation/   the dissertation
```

New plans, recordings, data sets, parameters and weights go to a new folder `rerun/`, so a new run never changes `data/` or `models/`. Tables and figures go to `results/`.

## The whole pipeline

| Step | Script | Needs | Time |
|---|---|---|---|
| Record the calibration motions | `1_calibration/record_excitation.py` | robot | |
| Calibrate at four mass bounds | `1_calibration/calibrate.py` | calibration archive | 35 to 40 min per bound |
| Cross-validate the bounds | `1_calibration/cross_validate.py` | calibration archive | several hours |
| Check both with a direct solver | `1_calibration/check_calibration.py` | calibration archive | 10 s |
| Validate on the held-out motion, Figure 4 | `1_calibration/validate_heldout.py` | this repository | 10 s |
| Plan and check the training motions | `2_training_data/generate_batches.py`, `check_batches_safety.py` | this repository | 1 min |
| Record the training motions and the idle power | `2_training_data/record_batch.py`, `record_idle.py` | robot | |
| Build the data set | `2_training_data/build_dataset.py` | training archive | 2 min |
| Train the network | `3_residual_network/train.py` | this repository | 10 s |
| Check the network size and the 2 J threshold | `3_residual_network/compare_architectures.py`, `exclusion_threshold_check.py` | this repository | 30 s |
| Generate, rank and select the candidates | `4_generate_and_select/generate_candidates.py` | this repository | 1 to 2 h |
| Run the selected motions | `4_generate_and_select/run_lab_session.py` | robot (`--dry` needs none) | |
| Analyse the session | `5_analysis/01` to `11` | this repository | 2 min |
| Repeat the main results with a second program | `check_independently.py` | this repository, archives for two of eight parts | 1 to 5 min |
| Check all motions against the safety limits | `check_safety.py` | this repository for the session, archives for the rest | 1 to 8 min |

The two archives hold the raw recordings of the calibration and of the training motions. They are too large for the repository and are attached to its Release page. [data/README.md](data/README.md) explains how to add them and describes every file and column.

## Names in the files

| Dissertation | Files | Task |
|---|---|---|
| T1 | `T01` | conveyor transfer |
| T2 | `T02` | high-shelf palletising |
| T3 | `T04` | obstacle avoidance |
| T4 | `T05` | linear welding |
| T5 | `T09` | base rotation, 180 degrees |
| T6 | `T11` | deep transfer, the detailed case study |

`greedy` is the time-only model, `white` is the white-box model and `full` is the full grey-box model.

## Using the robot

Scripts that start with `record_` and `run_` move a real arm. They need a Kinova Gen3 with 7 joints and a Robotiq 2F-85 gripper, ROS2 Humble with the `ros2_kortex` driver, and the Kinova Kortex Python API. The safety limits fit the laboratory of this study. Walls, tables and other objects are not in the model, and the self-collision check does not include the gripper. Adapt the limits to your own cell, start with slow motions, and keep a hand on the emergency stop.

The address and the login are read from `KINOVA_IP`, `KINOVA_USER` and `KINOVA_PASSWORD`. Without them the scripts use the factory defaults.

## Documentation

- [data/README.md](data/README.md): all data files, columns and units
- [docs/PROVENANCE.md](docs/PROVENANCE.md): where each script comes from, what was changed for publication, what was checked

## Licence and citation

The code has the [MIT licence](LICENSE). The data, the trained models, the tables and the figures have the [CC BY 4.0 licence](LICENSE-DATA). The dissertation is © 2026 Abubakr Al-Ghurazi. The robot description `models/gen3_2f85.urdf` comes from Kinova and keeps its own licence, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

If you use this work, please cite the dissertation. GitHub shows the reference under "Cite this repository".
