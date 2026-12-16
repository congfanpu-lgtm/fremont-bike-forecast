"""Paths, dates, feature sets and hyper-parameters. Everything tunable lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FLOW_CSV = ROOT / "data" / "raw" / "fremont_bridge.csv"
WEATHER_JSON = ROOT / "data" / "raw" / "openmeteo_prevruns_ecmwf_ifs025.json"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
DEMO_DIR = ROOT / "demo"

# Direct download link for checkpoints/V2_seed0.pt, used by the demo when the
# local file is missing.
MODEL_URL = "https://github.com/congfanpu-lgtm/fremont-bike-forecast/raw/main/checkpoints/V2_seed0.pt"

# ---- data -------------------------------------------------------------------
TZ = "America/Los_Angeles"          # everything is aligned to Seattle wall-clock time
STUDY_START = "2024-02-05 00:00"    # first hour with complete 0.25-degree IFS forecasts
STUDY_END = "2026-09-30 23:00"
HIST = 168                          # encoder sees the past 168 hours
HORIZON = 24                        # decoder predicts hours T .. T+23

# Issue-time (T) ranges, inclusive. A forecast issued at T predicts T .. T+23.
# Val and test both lie in the period of the new bike counter (from 2026-01-20).
SPLITS = {
    "train": ("2024-02-12 00:00", "2026-01-19 00:00"),
    "val": ("2026-01-20 00:00", "2026-03-31 00:00"),
    "test": ("2026-04-01 00:00", "2026-09-30 00:00"),
}
NORM_END = "2026-01-19 23:00"       # z-score statistics use rows up to here (train only)

RAIN_MM = 0.1                       # an hour is "rainy" if forecast precipitation >= this

# ---- features ---------------------------------------------------------------
CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
WX = ["temp", "wind", "precip"]
# <var>_hist = forecast made >= 24 h ahead (previous_day1), used for hours before T
# <var>_fut  = forecast made >= 48 h ahead (previous_day2), used for hours T .. T+23


def _enc(wx, cal=True):
    return ["flow"] + [f"{v}_hist" for v in wx] + (CAL if cal else [])


def _dec(wx, cal=True):
    return [f"{v}_fut" for v in wx] + (CAL if cal else [])


CONFIGS = {
    "V1": {"enc": _enc([]), "dec": _dec([])},                      # no weather
    "V2": {"enc": _enc(WX), "dec": _dec(WX)},                      # main model
    "V3": {"enc": _enc(WX), "dec": _dec([])},                      # past weather only
    "V4": {"enc": _enc([], cal=False), "dec": _dec([], cal=False)},    # traffic only: no decoder features, see windows()
    "A-cal": {"enc": _enc(WX, cal=False), "dec": _dec(WX, cal=False)},
    "A-temp": {"enc": _enc(["wind", "precip"]), "dec": _dec(["wind", "precip"])},
    "A-wind": {"enc": _enc(["temp", "precip"]), "dec": _dec(["temp", "precip"])},
    "A-precip": {"enc": _enc(["temp", "wind"]), "dec": _dec(["temp", "wind"])},
}
# Ridge baselines reuse the (flattened) inputs of an LSTM configuration.
RIDGE = {"B2": "V2", "B2-noW": "V1", "B2-noWind": "A-wind"}   # Ridge name -> LSTM configuration with the same inputs
RIDGE_ALPHAS = [0.1, 1, 10, 100, 1000, 10000]     # chosen on validation MAE

# ---- LSTM training ----------------------------------------------------------
SEEDS = list(range(10))
HIDDEN = 32
MAX_EPOCHS = 100
PATIENCE = 10                       # early stopping on validation MAE
GRAD_CLIP = 1.0
# Chosen once on V1 (no weather) with `python src/main.py tune`, then shared by
# every LSTM configuration. See results/tuning_v1.csv.
LR = 3e-3
BATCH = 64
LOG1P = False                       # log1p-transform the flow before z-scoring (clearly worse on val)
TUNE_GRID = {"lr": [1e-3, 3e-3], "batch": [64, 256], "log1p": [False, True]}
TUNE_SEEDS = [0, 1]
