# Do weather forecasts improve 24-hour bike-traffic forecasts on Seattle's Fremont Bridge?

EEP 596C final project · Lanqin Yang, Fanpu Cong, Haozhuo Guo

## Overview

**Task.** At an issue time *T* we predict the hourly number of bikes and scooters crossing the Fremont Bridge for the next 24 hours (*T* … *T*+23), from the previous 168 hours of counts, calendar features and **weather forecasts** (temperature, wind speed, precipitation).

**Question.** Does a weather forecast improve the prediction beyond what the daily and weekly traffic pattern already gives?

**Answer.** Yes. On the held-out test set (April–September 2026):

- Adding weather lowers the LSTM's MAE from 36.7 to 33.9 bikes/hour (−8%), and a Ridge regression's from 36.4 to 33.8 (−7%).
- The gain comes from the forecast for the *coming* 24 hours. An LSTM that only sees past weather (V3) is no better than one with no weather.
- The gain is concentrated in rainy hours: the LSTM's MAE is 34.8 with weather vs 45.1 without (−23%). In dry hours it is 33.8 vs 35.7.
- A single LSTM with weather and the much simpler Ridge with weather are tied overall (33.9 ± 3.5 vs 33.8). Both beat the seasonal-naive baseline (44.6) by about 24%.
- Averaging the forecasts of the 10 seeds lowers the LSTM's MAE to 32.0. The **final model**, chosen on the validation set, is that ensemble without the wind forecast: MAE 28.1, which is 16% below Ridge with the same inputs (33.7) and 37% below seasonal naive.

**Models**

| ID | Model | Inputs |
| --- | --- | --- |
| B1 | Seasonal naive | count at the same hour one week earlier |
| B2-noW | Ridge regression | past counts + calendar |
| B2 | Ridge regression | past counts + calendar + weather |
| V1 | Seq2Seq LSTM | past counts + calendar |
| **V2** | **Seq2Seq LSTM (main model)** | past counts + calendar + past and future weather forecasts |
| V3 | Seq2Seq LSTM | past counts + calendar + past weather only |
| V4 | Seq2Seq LSTM | past counts only (no calendar, no weather) |
| A-cal, A-temp, A-wind, A-precip | Seq2Seq LSTM | V2 with one input removed (ablation) |
| B2-noWind | Ridge regression | the inputs of A-wind (B2 without wind) |
| `<ID>-ens` | Seed ensemble | the forecasts of the 10 seeds of one LSTM configuration, averaged hour by hour |
| **A-wind-ens** | **Final model** | V2 without the wind forecast, 10 seeds averaged: the ensemble with the lowest validation MAE |

The LSTM has a one-layer encoder (hidden size 32) over the past 168 hours and a one-layer decoder that reads the known future inputs of each target hour. V4 has no such inputs, so its decoder reads a constant zero. Every LSTM configuration is trained with 10 random seeds and the same hyper-parameters.

**Two ways of issuing forecasts** are evaluated with the same trained models: *hourly rolling* (a new 24-hour forecast every hour) and *daily* (one forecast at 00:00 for that calendar day).

**No information leakage.** Future weather inputs are forecasts made at least 48 hours before the hour they describe (Open-Meteo `previous_day2`), so they already exist at the issue time. Normalisation uses training data only, and all model selection uses the validation set only. `python src/main.py prepare` runs a self-check that fails if any of these rules is broken. Details are in [`docs/design.md`](docs/design.md) (in Chinese).

**Data** (in `data/raw/`, no download needed)

- Hourly counts: Seattle Open Data, *Fremont Bridge – Combined Bicycle and Scooter Counter*.
- Weather forecasts: Open-Meteo Previous Runs API, ECMWF IFS 0.25°.
- Study period 2024-02-05 to 2026-09-30. Train: issue times to 2026-01-19; validation: 2026-01-20 to 2026-03-31; test: 2026-04-01 to 2026-09-30.

## Setup

Python 3.12. A GPU is optional.

```bash
git clone https://github.com/congfanpu-lgtm/fremont-bike-forecast.git
cd fremont-bike-forecast
conda create -n fremont python=3.12 -y
conda activate fremont
pip install -r requirements.txt
```

The reported numbers were produced on Linux with an NVIDIA RTX 5080 (CUDA). The code picks CUDA, Apple MPS or CPU automatically; `--device cpu` forces one.

## How to Run

All commands are run from the repository root.

| Command | What it does | Time |
| --- | --- | --- |
| `python src/main.py prepare` | Loads the data and runs the leakage self-check | seconds |
| `python src/main.py evaluate` | Evaluates the baselines and the trained checkpoints in `checkpoints/`, writes every table and figure to `results/` | under 1 min |
| `python src/main.py train` | Retrains all 8 LSTM configurations × 10 seeds, overwriting `checkpoints/` | 17 min on the GPU above, a bit under 2 h on a laptop CPU |
| `python src/main.py all` | `prepare` + `train` + `evaluate`: raw data to final results | as above |
| `python src/main.py demo` | One 24-hour forecast from `demo/sample_input.csv` | seconds |

To reproduce the results without retraining, run `python src/main.py evaluate`.

Options: `--configs V1 V2` and `--seeds 0 1 2` restrict `train` to some configurations or seeds; `--device cuda|mps|cpu`.

**Demo.** Open `demo/demo.ipynb` and run all cells (or run `python src/main.py demo`). It loads the V2 checkpoint, forecasts the 24 hours of the sample input (a rainy weekday from the test set) and saves `results/demo_prediction.csv` and `results/demo_prediction.png`.

**Hyper-parameters** are in `config.py`. Learning rate (3e-3), batch size (64) and the choice not to log-transform the counts were selected once on V1, the model *without* weather, using validation MAE (`python src/main.py tune`, results in `results/tuning_v1.csv`), and then reused for every LSTM configuration. Adam, MSE loss, at most 100 epochs, early stopping on validation MAE with patience 10, gradient clipping at 1.0. The Ridge penalty is chosen on validation MAE.

## Expected Output

`python src/main.py evaluate` prints the main table, names the final model, and writes to `results/`:

| File | Content |
| --- | --- |
| `metrics_test.csv`, `metrics_val.csv` | MAE, RMSE, WAPE and bias for every model and both forecast modes (mean and standard deviation over seeds; `-ens` rows are seed ensembles) |
| `metrics_test_per_seed.csv` | The same per seed |
| `ablation.csv`, `ablation.png` | Change in test MAE when one input is removed from V2 |
| `rain_vs_dry.csv` | Test MAE in hours with and without forecast rain |
| `horizon_mae.csv`, `horizon_mae.png` | Test MAE by lead time, 0 to 23 hours |
| `hourly_mae.csv`, `hourly_mae.png` | Test MAE by hour of day, with morning-peak, evening-peak and off-peak summaries |
| `example_week.png` | Forecast vs actual for one test week with rain |
| `train_log.csv`, `tuning_v1.csv` | Validation MAE and best epoch of every run; the hyper-parameter grid |

**Main result** (test set, MAE in bikes and scooters per hour; ± is the standard deviation over 10 seeds):

| Model | Hourly rolling | Daily at 00:00 | WAPE (hourly rolling) |
| --- | --- | --- | --- |
| B1 seasonal naive | 44.6 | 44.5 | 24.7% |
| B2-noW Ridge, no weather | 36.4 | 38.5 | 20.2% |
| B2 Ridge + weather | 33.8 | 34.8 | 18.8% |
| V1 LSTM, no weather | 36.7 ± 1.6 | 39.5 ± 1.6 | 20.4% |
| **V2 LSTM + weather** | **33.9 ± 3.5** | **35.5 ± 4.3** | **18.8%** |
| V3 LSTM, past weather only | 37.0 ± 2.7 | 39.3 ± 2.9 | 20.5% |
| V4 LSTM, past counts only | 42.7 ± 2.5 | 46.1 ± 2.5 | 23.7% |
| A-cal (V2 without calendar) | 39.9 ± 3.4 | 41.1 ± 4.0 | 22.2% |
| A-temp (V2 without temperature) | 33.8 ± 2.4 | 34.9 ± 2.5 | 18.8% |
| A-wind (V2 without wind) | 30.1 ± 1.1 | 31.1 ± 1.3 | 16.7% |
| A-precip (V2 without precipitation) | 33.9 ± 2.2 | 35.8 ± 3.1 | 18.8% |
| B2-noWind Ridge, without wind | 33.7 | 34.7 | 18.7% |
| V1-ens (V1, 10 seeds averaged) | 34.9 | 37.7 | 19.4% |
| V2-ens (V2, 10 seeds averaged) | 32.0 | 33.6 | 17.7% |
| **A-wind-ens, final model** | **28.1** | **29.2** | **15.6%** |

![Forecast error by lead time](results/horizon_mae.png)

![Ablation](results/ablation.png)

![One test week](results/example_week.png)

What the ablation shows: the calendar features matter most (+6.0 MAE when removed). Removing all weather costs 2.8, but removing precipitation or temperature alone changes nothing measurable, because the weather variables partly carry the same signal. Removing the wind forecast *improves* the model by 3.8. The validation set shows the same (MAE 23.0 without wind, 24.0 with it).

**Calendar against weather.** V4, which sees past counts only, completes a 2 × 2 comparison (test MAE, hourly rolling):

| | Without calendar | With calendar | Calendar effect |
| --- | --- | --- | --- |
| **Without weather** | 42.7 (V4) | 36.7 (V1) | −6.0 (−14%) |
| **With weather** | 39.9 (A-cal) | 33.9 (V2) | −6.0 (−15%) |
| **Weather effect** | −2.8 (−7%) | −2.8 (−8%) | |

The calendar helps about twice as much as the weather, and the two effects add up: there is no measurable interaction (−0.1 ± 1.8, standard error). From past counts alone, the LSTM is only about as good as repeating last week: 42.7 against 44.6 for seasonal naive when a forecast is issued every hour, 46.1 against 44.5 when it is issued at 00:00.

**Final model.** Two steps were added after the planned experiments, both decided on the validation set:

1. The forecasts of the 10 seeds are averaged. This removes the spread between seeds and can never be worse than the average single model.
2. Of the seven original ensembles (all except V4, which was added later), the one with the lowest validation MAE is used. That is V2 without wind (validation MAE 21.7, against 22.7 for V2). `evaluate` makes this choice itself and prints it, and also checks that V4 as an extra candidate would not change it:

```
final model (seed ensemble with the lowest validation MAE): A-wind-ens, validation MAE 21.69, test MAE 28.12
with V4-ens (validation MAE 29.02) as an extra candidate: A-wind-ens
```

On the test set the final model reaches 28.1, against 33.7 for Ridge with the same inputs and 33.9 for a single V2. In the evening peak its MAE is 54.5, against 70.8. V2 remains the pre-specified model for the research question, and the effect of weather is the same for ensembles: 32.0 with weather, 34.9 without.

The demo prints one line such as:

```
issue time 2026-04-01 00:00:00: MAE V2 11.2, seasonal naive 49.2 -> results/demo_prediction.csv, .png
```

Retraining reproduces the numbers exactly on the same hardware and library versions. On other hardware the LSTM numbers differ slightly, within the reported spread across seeds.

### Limitations

- **The counter was replaced during the study period.** The original counter was retired on 2025-06-28, temporary counters were used until mid-January 2026, and the readings changed character both times (for example, the weekday morning-to-evening peak ratio went from 0.72 to about 1.4 and back). Validation and test use only the new counter, while training has no data from it.
- **Level shift.** The test period averages 180 counts/hour against 114 in training. All trained models under-predict on the test set, the LSTMs by 15 to 26 counts/hour on average (`Bias` column). This also explains most of the spread between seeds. Adding the validation period, the only data from the new counter before the test period, to the training data was tried and made no measurable difference (final model 28.8 against 28.1, still under-predicting), so it is not part of this repository. A likely reason is that those ten weeks are winter weeks, whose traffic level is close to the training average.
- **Season.** The test set covers April to September only; about 11% of its hours have forecast rain.
- **Weather data.** The forecast grid point is about 14 km from the bridge, and the model's native resolution is 3 hours (hourly values are interpolated). Forecasts are taken at a fixed lead time rather than from individual model runs; using 48-hour-old forecasts can only understate the value of weather.
- **The final model was defined after the first results were known.** Averaging seeds and leaving out wind were not in the original plan. Both choices rest on validation results only, but the idea of leaving out wind came from the ablation, whose test results had already been seen. The planned comparison (V1, V2, V3 and the ablations as single models) is reported unchanged.
- **V4 was added last**, after the test results of all other models were known. It uses the same hyper-parameters and seeds as the other LSTMs, is not a candidate for the final model, and changes none of the other numbers.
- Holidays are not modelled.
- **One early look at the test set.** Before the protocol was final, a Ridge pilot was scored on the test set to check feasibility. The split and the choice of forecast lead time were decided from the data audit and the forecast publication schedule, and no hyper-parameter, input or model was selected on test results. The decision not to rescale each window by its own mean was made on validation; that it would have reduced the test bias was seen only afterwards and is not used.

## Pre-trained Model Link

All trained weights are included in this repository under `checkpoints/` (80 files of about 45 KB: 8 configurations × 10 seeds, named `<config>_seed<n>.pt`). The demo uses `checkpoints/V2_seed0.pt`; the final model is the average of the ten `A-wind_seed*.pt` files.

Direct download of the main model (V2, seed 0): [V2_seed0.pt](https://github.com/congfanpu-lgtm/fremont-bike-forecast/raw/main/checkpoints/V2_seed0.pt). `MODEL_URL` in `config.py` is the same link, so the demo downloads the file by itself when `checkpoints/V2_seed0.pt` is missing.

## Acknowledgments

- Bike and scooter counts: Seattle Department of Transportation, via [Seattle Open Data](https://data.seattle.gov/d/65db-xm6k).
- Weather forecasts: [Open-Meteo](https://open-meteo.com/) Previous Runs API, licensed CC BY 4.0, based on the ECMWF IFS open-data forecasts.
- Built with PyTorch, scikit-learn, pandas, NumPy and Matplotlib.
