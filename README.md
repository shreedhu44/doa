# Depth of anesthesia forecasting

Code, trained weights and machine-readable results for *Calibrated Depth of Anesthesia Forecasting from BIS, EEG and Drug Histories: A Causal Recurrent Model with Episode-Level Alerts*.

The model forecasts the Bispectral Index (BIS) 30, 60 and 120 s ahead from the last 300 s of BIS, EEG spectral features and propofol/remifentanil infusion data. Separate convolutional encoders feed a two-layer GRU with forecast, band and quantile heads. The quantiles are conformally calibrated to 95% intervals, and training simulates sensor gaps.

The results of the paper correspond to release **v2.0**.

| File | Content |
|---|---|
| [`MANIFEST.md`](MANIFEST.md) | Every table and figure of the paper, with the commands, configuration and result file that produce it |
| [`METHODS.md`](METHODS.md) | Exact processing rules: time base, EEG bins, labels, partitions, sampling, training, calibration, phases, alerts |
| `data/` | Cohort and fixed partition, cross-validation folds, sampled forecast origins, drug data of every case, screened recordings without a valid window |
| `results/` | Paired comparisons, alert counts, tuning and run tables, supplementary tables |
| `weights/` | Trained networks of the proposed model (three horizons, five seeds) |

## Setup

```
pip install -r requirements.txt
```

Tested with Python 3.14, PyTorch 2.13, NumPy 2.5, SciPy 1.18, scikit-learn 1.9, XGBoost 3.3 and vitaldb 1.7. Training needs a CUDA GPU with about 8 GB and about 16 GB of RAM; the forecasting example below runs on a CPU. The environment variables `DOA_CACHE`, `DOA_ARRAYS` and `DOA_RUNS` change where data, arrays and runs are stored (defaults: `cache/`, `cache/arrays/`, `runs/`).

## Forecast with the trained model

```
python scripts/forecast_case.py 711 --horizon 60
```

downloads recording 711 from VitalDB (a test patient), computes the inputs second by second and writes the forecast, its calibrated 95% interval and the observed BIS for every 10-s origin to `forecast.csv`. No training data are needed. `--seed 0..4` selects one of the five trained networks of the horizon.

## Preparing the dataset

The recordings are part of the public [VitalDB](https://vitaldb.net) database (6,388 surgical cases) and are read through the `vitaldb` Python package; no files have to be downloaded by hand. Please observe the VitalDB data use terms.

1. `data/cohort_split.csv` lists the 4,501 cases (4,382 patients) of the study with their patient identifier and their partition (train, validation or test; no patient is in two partitions). `python analysis/cohort_flow.py` reports the selection of these cases from the VitalDB metadata (counts in `results/cohort_flow.json`), and `data/case_groups.csv` states for every case whether propofol, remifentanil and volatile-agent data are recorded.
2. `python scripts/build_dataset.py [--workers 8]` downloads the tracks of every case, aligns them at 1 Hz, computes the seven EEG features of every second and writes one file per case to `cache/cases/` and the concatenated arrays to `cache/arrays/` (about 4.2 GB). The download takes several hours; an interrupted run resumes at the first missing case.
3. `python analysis/signal_quality.py` adds the per-second signal-quality index, which the analyses of label quality, natural gaps and lag use.
4. `python scripts/make_folds.py --check` and `python scripts/export_origins.py --check` confirm that the folds and the sampled forecast origins derived from the built arrays are those of `data/folds.csv` and `data/origins/`.

`METHODS.md` gives the rules for time stamps, missing values, EEG frames, labels and exclusions.

## Reproducing the results

| Step | Command |
|---|---|
| 1. Tune and train the networks (fixed partition, seeds 0-4) | `python scripts/train_networks.py --stage main` |
| 2. Gradient boosting and persistence | `python scripts/train_xgboost.py --stage main` |
| 3. PK-PD model and classical regressors | `python scripts/train_classical.py` |
| 4. Baselines with the inputs of the proposed model | `python scripts/train_networks.py --stage compact` and `python scripts/train_xgboost.py --stage compact` |
| 5. Cross-validation with fixed settings | `python scripts/train_networks.py --stage cv` and `python scripts/train_xgboost.py --stage cv` |
| 6. Nested cross-validation | `python scripts/train_networks.py --stage nested` and `python scripts/train_xgboost.py --stage nested` |
| 7. Sensitivity analysis with inputs limited to the training range | `python scripts/train_networks.py --stage clip` |
| 8. Accuracy, paired comparisons, phases | `python scripts/evaluate.py --stage main` and `python scripts/evaluate.py --stage cv` |
| 9. Forecasts on complete recordings | `python scripts/predict_streams.py` |
| 10. Intervals, sensor gaps, alerts | `python scripts/evaluate_intervals.py`, `python scripts/evaluate_gaps.py`, `python scripts/evaluate_alerts.py` |
| 11. Replay test and CPU latency | `python scripts/replay_test.py` and `python scripts/latency.py` |
| 12. Further analyses | the scripts in `analysis/`, see `MANIFEST.md` |

Trained networks, their test predictions and a log with the setting, the per-epoch history and the retained checkpoint are kept in `runs/`; a run that exists is skipped when a script is started again. On one 8 GB GPU (RTX 2070 Super) the networks of the fixed partition take about six hours and the networks of the nested cross-validation about ten hours.

**Hyperparameters and seeds.** The search grids are at the top of `scripts/train_networks.py` and `scripts/train_xgboost.py` (12 settings per model and horizon), the selected settings in `results/selected_settings.json`, and every tuning run in `results/tuning.csv`. Training seeds are 0-4 on the fixed partition and 0 in tuning and in every fold; the seeds of sampling, batch order, gap simulation and bootstrap are fixed in the code and listed in `METHODS.md`. `results/runs.csv` lists every training run with its setting, seed, fold, retained checkpoint and scores.

## Layout

- `doa/`: configuration, features, partitions, models, training and metrics
- `scripts/`: data preparation, training, evaluation and the forecasting example
- `analysis/`: analyses that build on the trained models (cohort, label quality, intervals, alerts, nested cross-validation)
- `data/`, `results/`, `weights/`: see the table above

The code is for research on recorded data and is not intended for clinical use.
