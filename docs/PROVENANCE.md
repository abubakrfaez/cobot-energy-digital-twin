# Where the code comes from and what was checked

The project folder contained several generations of scripts and recordings. This repository holds only the versions behind the final dissertation. Each script was traced back from the tables and figures of the dissertation. The results were then confirmed by running the scripts again, see [What was checked](#what-was-checked).

## Origin of each script

`code/1_calibration/`

| Script | File in the project folder | Dissertation |
|---|---|---|
| `record_excitation.py` | `excitation_recorder.py`, `medium_recorder.py` and `fast_recorder.py`, joined | Section 3.4 |
| `calibrate.py` | `src/calibrate_pinocchio.py` | Section 3.4 |
| `cross_validate.py` | `src/calibrate_cv.py` | Table 3, Appendix D |
| `validate_heldout.py` | `src/validate_calibration_final.py` | Figure 4 |

`code/2_training_data/`

| Script | File in the project folder | Dissertation |
|---|---|---|
| `generate_batches.py` | `src/generate_trajectories.py` (settings restored, see below), `src/generate_additional_100.py` and `src/generate_new_batches.py`, joined | Appendix E |
| `check_batches_safety.py` | `src/safety_check_batches.py` | Appendix E |
| `record_batch.py` | `src/run_batch.py` | Section 3.5, Appendix B |
| `record_idle.py` | `src/record_idle_FINAL.py` | Table K.1 |
| `build_dataset.py` | `src/process_all_data.py` | Section 3.5, Appendix F |

`code/3_residual_network/`

| Script | File in the project folder | Dissertation |
|---|---|---|
| `train.py` | `src/train_full.py` | Section 3.6, Appendix H |
| `compare_architectures.py` | `fix_scripts/arch_val_check.py` | Table H.3 |
| `exclusion_threshold_check.py` | `fix_scripts/low_delta_bias_check.py` | Appendix G |

`code/4_generate_and_select/`

| Script | File in the project folder | Dissertation |
|---|---|---|
| `generate_candidates.py` | `src/generate_ABLATION_V3.py` | Section 3.7, Appendix I |
| `run_lab_session.py` | `src/run_lab_ABLATION.py` | Section 4.1, Appendix C.2 |

`code/5_analysis/`

| Script | File in the project folder | Dissertation |
|---|---|---|
| `01_measure_session.py` | `src/analyse_ablation_FULL.py`, first part | Section 4.1 |
| `02_identify_t6_recordings.py` | `fix_scripts/identify_T6_survivors.py` | Table L.1 |
| `03_final_metrics.py` | `src/analyse_ablation_FULL.py`, `fix_scripts/recompute_metrics_from_corrected.py` | Sections 4.2 to 4.8 |
| `04_joint_shares.py` | `reanalyse_joint_shares.py` | Figure 11 |
| `05_mechanical_convention.py` | `fix_scripts/emech_convention_check.py` | Table J.1 |
| `06_pool_position.py` | `fix_scripts/pool_baseline_check.py` | Table M.1 |
| `07_idle_characterisation.py` | `fix_scripts/verify_change1.py` | Tables K.1, K.3 |
| `08_training_idle_offset.py` | `fix_scripts/training_idle_offset_check.py` | Table K.2 |
| `09_retrain_on_own_idle.py` | `fix_scripts/retrain_on_own_idle.py` | Section 4.7 |
| `10_figures.py` | `generate_all_figures.py` | Figures 6 to 12 |
| `11_figure_ablation_design.py` | `generate_fig_4_1_flowchart.py` | Figure 5 |

Six scripts are new. They check the results and were not used for the dissertation:

| Script | What it checks |
|---|---|
| `1_calibration/check_calibration.py` | the calibration, with a direct solver |
| `3_residual_network/contact_recordings_check.py` | the influence of two recordings with a contact |
| `reproduce_chapter4.py` | runs stage 5 and the next script |
| `verify_dissertation_numbers.py` | 888 numbers of the dissertation |
| `check_independently.py` | the main results, with a second program that shares no code with the rest |
| `check_safety.py` | all motions against the safety limits, and all recordings searched for contacts |

## What was changed for publication

- Paths start at the repository instead of a private folder. Input files are read in compressed form.
- New plans, recordings, data sets, parameters and weights go to `rerun/`, so a new run cannot overwrite `data/` and `models/`.
- Comments and messages are in English. Headers were rewritten where they described an older version.
- The address and the login of the robot come from environment variables.
- Unused lines were removed, for example a plotting import and settings that a later line replaced.
- Some scripts now also save the numbers that they only printed before.
- `03_final_metrics.py` joins two scripts and adds the secondary numbers of Sections 4.3 to 4.8.
- `07_idle_characterisation.py` names the stationary recordings by their files and dates instead of a state of the gripper, and it includes the fourth recording.
- Figure 5 uses the wording of the final dissertation.
- `record_excitation.py` joins the three recorders of the slow, medium and fast calibration motions, and `generate_batches.py` the three planners of the training batches. The originals were copies of each other with other settings. The joined scripts have one copy of the code and a table of the settings. The slow calibration set now starts with a test motion and checks joint 4, as the medium and fast sets did.
- The scripts that plan and record the calibration and training motions use one set of limits for new motions, with a floor of 0.20 m. With `--check`, both planning scripts make the stored plans again with their old settings.
- `record_batch.py` uses its optional first index, which it read but did not use.

Apart from these safety limits and the script in the next section, the calculations are the same as before. Most scripts were compared with their originals statement by statement. The two joined scripts were compared through their plans. `01`, `03`, `07` and `09` of stage 5 were written again in a shorter form and were compared through their results.

## One restored script

The project folder kept only a later version of the script that planned the batches `rand1` and `rand2`. The plans of that later version were never executed. The settings of the executed version were recovered from the stored plans: a schedule of 200 motions, three speed groups, the shortest segment time, and a safety floor of 0.15 m for `rand1` and 0.20 m for `rand2`. The project log documents every change of the script. The version of 15 June 2026 was rebuilt from it, has the same settings and gives the same plans.

These settings are the batches `rand1` and `rand2` of `generate_batches.py`. Its `--check` writes the stored plans again, identical to the last digit. It also gives the ten plans of `rand1` that a later run had overwritten. All 100 recordings follow the plans in path and timing.

The floor was 0.15 m when `rand1` was planned and recorded. It was raised to 0.20 m afterwards, because the gripper had touched the table in `rand1_40`. Ten of the stored `rand1` plans go below 0.20 m, and `record_batch.py` would skip them today. A new run of `generate_batches.py` plans `rand1` with 0.20 m, like every other batch.

## What was checked

| Check | Result |
|---|---|
| Compressed recordings against the originals | all 400 identical |
| The session of Chapter 4 against a backup copy of 31 July 2026 | identical |
| Rebuilt training data set against the published file | identical, byte by byte |
| Network trained again against the deployed weights | identical with 8 or 16 threads, differences of 1e-7 with 1 or 3 threads |
| Calibration at the selected bound of 20 %, run again with `calibrate.py` | largest parameter difference 1.2e-8 |
| All 24 calibration fits, solved again with a direct method | RMSE equal to 6 decimals |
| Plans of the 30 calibration motions, made again by `record_excitation.py --check` from the stored start pose | identical |
| Stored plans of `rand1`, `rand2`, `add_batch1` and `add_batch2`, made again by `generate_batches.py --check` | identical |
| New plans of all nine batches, against `check_batches_safety.py` and the checks of `record_batch.py` | all 450 pass |
| `record_excitation.py` with a simulated arm in ROS2, on one computer without a robot | records as the old recorders did, and stops when the arm cannot be read, does not move, or starts near the limit of joint 4 |
| Path and timing of the 30 calibration recordings and of 189 training recordings against their plans | RMS difference below 0.004 rad |
| Candidates and selected motions, generated again with `generate_candidates.py` (1 h 47 min) | all three files identical, byte by byte |
| The 60 x 3 saved predictions, computed again with the published parameters and weights | largest difference below 1e-3 J |
| Tables of Chapter 4 against the final tables of the project | identical |
| Figures 6 to 12 against the final figures of the project | identical, pixel by pixel |
| 888 numbers of the dissertation against the repository | 887 agree, one misprint |
| Second program without shared code: calibration at all four bounds, data set, predictions, measured energies, Chapter 4 | 37 comparisons with 18,897 values, all agree |
| All motions against the safety limits, all recordings searched for contacts | `results/tables/safety_check.csv` and `results/tables/contact_search.csv` |

`results/tables/verification.csv` lists the 888 comparisons with the dissertation, `results/tables/independent_check.csv` those of the second program.

`calibrate.py` at the other three bounds and `cross_validate.py` were not run again on all samples, because they take many hours. Their results were confirmed with the direct method, and the three bounds also with the second program. `cross_validate.py` was also run completely on one hundredth of the samples and gave nearly the same errors (0.540 instead of 0.539 N.m at the selected bound).

## Recordings that are not here

The project folder also holds recordings of other laboratory sessions (tests, older task definitions, a first version of the ablation) and five longer fast recordings of 42 s (`fast_traj_3` to `fast_traj_7`) that the calibration leaves out. The dissertation does not use them, so they are not in this repository. The plans of the batches `new_F`, `new_H`, `new_I` and `new_J` do not exist any more (see [data/README.md](../data/README.md)), and 19 recordings of task T6 were lost during the session (Appendix L).
