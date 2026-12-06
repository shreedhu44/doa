# Manifest: from every published result to its configuration

Release v2.0. Each table and figure of the paper and of its supplementary material is linked to the preprocessing, partition, training and evaluation steps that produce it and to the machine-readable result in `results/`. Commands run from the repository root. `METHODS.md` states the rules; the configuration is in `doa/config.py` and at the top of each script.

## Common steps

| Key | Step | Command | Configuration |
|---|---|---|---|
| P | Preprocessing | `python scripts/build_dataset.py`, `python analysis/signal_quality.py` | `doa/config.py` (tracks, window 300 s, stride 10 s, SQI ≥ 50), `doa/features.py` |
| S-fix | Fixed partition | - | `data/cohort_split.csv`, `data/origins/fixed.npz` |
| S-cv | Five patient-grouped folds | `python scripts/make_folds.py --check`, `python scripts/export_origins.py --check` | `data/folds.csv`, `data/origins/fold0.npz` ... `fold4.npz` |
| T-main | Networks, fixed partition, seeds 0-4 | `python scripts/train_networks.py --stage main` | `GRID`, `ANESNET_GRID`; selected settings in `results/selected_settings.json` |
| T-xgb | Gradient boosting and persistence, fixed partition | `python scripts/train_xgboost.py --stage main` | grid in the script; `results/selected_settings.json` |
| T-cls | PK-PD model and classical regressors | `python scripts/train_classical.py` | in the script |
| T-same | Baselines with the inputs of the proposed model | `python scripts/train_networks.py --stage compact`, `python scripts/train_xgboost.py --stage compact` | as T-main, inputs BIS, EEG and drugs |
| T-clip | Proposed model with inputs limited to the training range | `python scripts/train_networks.py --stage clip` | 0.01-99.99% range of the training patients |
| T-cv | Cross-validation with the settings of the fixed partition | `python scripts/train_networks.py --stage cv`, `python scripts/train_xgboost.py --stage cv` | seed 0 |
| T-nest | Nested cross-validation | `python scripts/train_networks.py --stage nested`, `python scripts/train_xgboost.py --stage nested` | 12 settings per model, fold and horizon; `results/tuning.csv` |
| F | Forecasts on complete recordings, quantiles | `python scripts/predict_streams.py` | every 10-s origin of the validation and test recordings |

Every training run, its setting, seed, fold, retained checkpoint and scores are listed in `results/runs.csv`.

## Paper

| Result | Steps | Evaluation | Machine-readable result |
|---|---|---|---|
| Fig. 2, Table 1: cohort selection and characteristics | P | `python analysis/cohort_flow.py` | `results/cohort_flow.json`, `data/case_groups.csv`, `data/cases_without_window.csv` |
| Table 2: data contract; replay test | P, T-main | `python scripts/replay_test.py --case-ids $(cat results/replay_cases.txt)`, the same with `--negative-control`; cases from `python analysis/replay_cases.py` | `results/replay.json`, `results/replay_negative_control.json` |
| Table 3: main comparison at 60 s | P, S-fix, T-main, T-xgb, T-cls | `python scripts/evaluate.py --stage main` | `results/main.json` (`60` → `metrics`, `paired_MAE`) |
| Fig. 6: forecast against observed BIS | as Table 3 | test predictions of the proposed model (`runs/proposed_H60_s*.npz`) | `results/main.json` |
| Fig. 7: trajectories; lag of the forecast | F | `python analysis/lag.py` | `results/lag.json` |
| Table 4: inputs added to the BIS history | as Table 3; T-nest | `python scripts/evaluate.py --stage main`, `python analysis/nested_cv.py` | `results/main.json` (`paired_MAE`), `results/nested_cv.json` (`paired_nogaps_inputs`, `propofol_inputs`) |
| Table 5: forecast horizon | as Table 3 | `python scripts/evaluate.py --stage main`, `python analysis/target_quality.py`, `python analysis/frozen_inference.py --stage own` | `results/main.json`, `results/target_quality.json`, `results/frozen_own.json` |
| Table 6: MAE by phase | S-cv, T-nest | `python analysis/nested_cv.py` | `results/nested_cv.json` (`pooled` → horizon → `phase`) |
| Table 7: nested cross-validation | S-cv, T-nest, T-cv | `python analysis/nested_cv.py`, `python scripts/evaluate.py --stage cv` | `results/nested_cv.json` (`selection`, `pooled`), `results/cv.json` |
| Section 6.4: forecasts outside 0-100, clipping, clipped inputs | T-cv, T-nest, T-clip | `python analysis/output_range.py`, `python analysis/same_input.py`, `python analysis/frozen_inference.py --stage anesnet` | `results/output_range.json`, `results/same_input.json`, `results/frozen_anesnet.json` |
| Fig. 8: training curves | T-main | per-epoch history of the runs | `results/histories.json` |
| Fig. 9, Table 8: depth bands and detection of light and deep states | as Table 3 | `python scripts/evaluate.py --stage main` | `results/main.json` (`bands`) |
| Table 10: architectures with equal tuning and with equal inputs | T-main, T-xgb, T-same | `python scripts/evaluate.py --stage main`, `python analysis/same_input.py` | `results/main.json`, `results/same_input.json` |
| Table 11: classical regressors | T-cls | `python scripts/evaluate.py --stage main` | `results/main.json` |
| Table 12: prediction intervals | T-main, T-xgb, F | `python analysis/intervals.py` | `results/intervals.json`, `results/interval_calibration.csv` |
| Table 13: sensor gaps | T-main, T-xgb, F | `python scripts/evaluate_intervals.py`, `python scripts/evaluate_gaps.py`, `python analysis/frozen_inference.py --stage gaps`, `python analysis/natural_gaps.py` | `results/gaps.json`, `results/frozen_gaps.json`, `results/natural_gaps.json` |
| Table 14: alerts | T-main, T-xgb, F | `python scripts/evaluate_alerts.py`, `python analysis/alerts.py` | `results/alerts_operating_points.json`, `results/alerts.json` (counts of excursions, alarms and true alarms, rates, leads) |
| Section 6: latency of one forecast | T-main | `python scripts/latency.py` | printed |

Tables 9 and 15 and Figs. 1 and 3-5 hold no computed result.

## Supplementary tables

The tables are in `results/supplementary/` as CSV files.

| Table | Content | Source |
|---|---|---|
| S1 | Characteristics of included and excluded recordings | `results/cohort_flow.json` |
| S2 | Windows, cases and patients by fold, horizon and phase | `python analysis/window_counts.py` → `results/window_counts.json`, `results/window_counts_by_fold_horizon_phase.csv` |
| S3 | Replay test by type of origin | `results/replay.json`, `results/replay_negative_control.json` |
| S4 | Search spaces, budgets and selected settings | `results/tuning.csv`, `results/selected_settings.json`, `results/nested_cv.json` (`selection`) |
| S5 | Label quality at each horizon | `results/target_quality.json`, `results/frozen_own.json` |
| S6 | Intervals by phase and under naturally degraded input | `results/intervals.json`, `results/natural_gaps.json` |
| S7 | Forecasts outside 0-100 and clipping | `results/output_range.json`, `results/nested_cv.json`, `results/same_input.json` |
| S8 | Alerts at all horizons and alarm rates | `results/alerts.json` |
| S9 | Results by availability of propofol infusion data | `results/nested_cv.json` (`propofol`, `phase_propofol`) |

## Trained model

`weights/` holds the 15 trained networks of the proposed model (three horizons, seeds 0-4), the standardization statistics of the fixed partition and the interval offsets. See the README for their use.
