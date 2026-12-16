"""Entry point.

    python src/main.py prepare     # load data, run the leakage self-check
    python src/main.py train       # train every LSTM configuration x seed
    python src/main.py evaluate    # baselines + checkpoints -> results/
    python src/main.py all         # prepare + train + evaluate
    python src/main.py demo        # one forecast from demo/sample_input.csv
    python src/main.py tune        # hyper-parameter grid on V1 (already done; see config.py)
"""
import argparse
import copy
import itertools
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for config.py

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import config as C
from model import Seq2Seq, fit_ridge, seasonal_naive
from utils import (fit_scaler, inverse_flow, issue_positions, load_frame, metrics, plot_bars, plot_lines, plot_week,
                   selfcheck, transform, windows)

ORDER = ["B1", "B2", "B2-noW", "B2-noWind", "V1", "V2", "V3", "V4", "A-cal", "A-temp", "A-wind",
         "A-precip"]
ORDER += [m + "-ens" for m in C.CONFIGS]   # seed ensembles, built in collect_predictions
REMOVED = {"V1": "All weather (V1)", "V3": "Future forecast (V3)", "A-cal": "Calendar (A-cal)",
           "A-temp": "Temperature (A-temp)", "A-wind": "Wind (A-wind)", "A-precip": "Precipitation (A-precip)"}
STEPS = np.arange(C.HORIZON)


def pick_device(name=None):
    if name:
        return name
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def col_idx(cols, names):
    return [cols.index(c) for c in names]


def truth(frame, pos):
    return frame["flow"].to_numpy()[pos[:, None] + STEPS]


# ---- LSTM -------------------------------------------------------------------
@torch.no_grad()
def predict(model, data, pos, enc_idx, dec_idx, sc, batch=4096):
    model.eval()
    out = [model(*windows(data, pos[i:i + batch], enc_idx, dec_idx)[:2]).cpu().numpy()
           for i in range(0, len(pos), batch)]
    return inverse_flow(np.concatenate(out), sc)


def train_one(frame, name, seed, hp, device):
    """Train one configuration with early stopping on validation MAE. Returns a checkpoint dict."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    started = time.time()
    sc = fit_scaler(frame, hp["log1p"])
    data = torch.tensor(transform(frame, sc), device=device)
    cfg, cols = C.CONFIGS[name], list(frame.columns)
    enc_idx, dec_idx = col_idx(cols, cfg["enc"]), col_idx(cols, cfg["dec"])
    train_pos = torch.as_tensor(issue_positions(frame.index, "train"), device=device)
    val_pos = issue_positions(frame.index, "val")
    val_y = truth(frame, val_pos)

    model = Seq2Seq(len(enc_idx), len(dec_idx)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    shuffle = torch.Generator().manual_seed(seed)
    best_mae, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, C.MAX_EPOCHS + 1):
        model.train()
        order = train_pos[torch.randperm(len(train_pos), generator=shuffle).to(device)]
        for i in range(0, len(order), hp["batch"]):
            enc, dec, y = windows(data, order[i:i + hp["batch"]], enc_idx, dec_idx)
            loss = F.mse_loss(model(enc, dec), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
            opt.step()
        mae = float(np.abs(predict(model, data, val_pos, enc_idx, dec_idx, sc) - val_y).mean())
        if mae < best_mae:
            best_mae, best_epoch = mae, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= C.PATIENCE:
            break
    return {"config": name, "seed": seed, "state_dict": best_state, "scaler": sc, "hp": dict(hp),
            "val_mae": best_mae, "epoch": best_epoch, "seconds": time.time() - started}


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    cfg = C.CONFIGS[ck["config"]]
    model = Seq2Seq(len(cfg["enc"]), len(cfg["dec"])).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck


def forecast_window(window, ckpt_path, device="cpu"):
    """window: HIST + HORIZON hourly rows in raw units (columns as in load_frame()).
    Only the first HIST rows of `flow` are used as input. Returns HORIZON forecasts."""
    assert len(window) == C.HIST + C.HORIZON
    model, ck = load_checkpoint(ckpt_path, device)
    sc, cfg = ck["scaler"], C.CONFIGS[ck["config"]]
    x = torch.tensor(transform(window, sc), device=device)
    enc, dec, _ = windows(x, [C.HIST], col_idx(sc["cols"], cfg["enc"]), col_idx(sc["cols"], cfg["dec"]))
    with torch.no_grad():
        return inverse_flow(model(enc, dec).cpu().numpy()[0], sc)


# ---- commands ---------------------------------------------------------------
def cmd_prepare(args):
    frame = load_frame()
    sizes = selfcheck(frame)
    daily = {s: int((frame.index[issue_positions(frame.index, s)].hour == 0).sum()) for s in C.SPLITS}
    print(f"{len(frame)} hourly rows, {frame.index[0]} .. {frame.index[-1]}; leakage self-check passed")
    for s in C.SPLITS:
        print(f"  {s:5s} issue times {C.SPLITS[s][0]} .. {C.SPLITS[s][1]}: {sizes[s]} hourly, {daily[s]} daily")
    return frame


def cmd_tune(args):
    """Small grid on V1 (no weather); the winner is copied into config.py by hand."""
    frame, device, rows = load_frame(), pick_device(args.device), []
    for values in itertools.product(*C.TUNE_GRID.values()):
        hp = dict(zip(C.TUNE_GRID, values))
        runs = [train_one(frame, "V1", s, hp, device) for s in C.TUNE_SEEDS]
        rows.append({**hp, "val_mae": np.mean([r["val_mae"] for r in runs]),
                     "val_mae_per_seed": " ".join(f"{r['val_mae']:.2f}" for r in runs),
                     "epochs": " ".join(str(r["epoch"]) for r in runs)})
        print(rows[-1], flush=True)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    out = pd.DataFrame(rows).sort_values("val_mae")
    out.to_csv(C.RESULTS_DIR / "tuning_v1.csv", index=False, float_format="%.4g")
    print(out.to_string(index=False))


def cmd_train(args):
    frame, device = load_frame(), pick_device(args.device)
    hp = {"lr": C.LR, "batch": C.BATCH, "log1p": C.LOG1P}
    C.CKPT_DIR.mkdir(exist_ok=True)
    print(f"device={device} hp={hp}")
    for name, seed in itertools.product(args.configs, args.seeds):
        ck = train_one(frame, name, seed, hp, device)
        torch.save(ck, C.CKPT_DIR / f"{name}_seed{seed}.pt")
        print(f"  {name:8s} seed {seed}: val MAE {ck['val_mae']:.2f} at epoch {ck['epoch']} ({ck['seconds']:.0f}s)",
              flush=True)
    log = [torch.load(p, map_location="cpu") for p in sorted(C.CKPT_DIR.glob("*_seed*.pt"))]
    C.RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame([{"config": c["config"], "seed": c["seed"], "val_mae": c["val_mae"], "best_epoch": c["epoch"],
                   "seconds": c["seconds"], **c["hp"]} for c in log]
                 ).to_csv(C.RESULTS_DIR / "train_log.csv", index=False, float_format="%.4g")


def collect_predictions(frame, device):
    """{split: {model: [prediction per seed]}} for val and test, in raw counts."""
    cols, flow = list(frame.columns), frame["flow"].to_numpy()
    pos = {s: issue_positions(frame.index, s) for s in C.SPLITS}
    preds = {s: {"B1": [seasonal_naive(flow, pos[s])]} for s in ("val", "test")}

    sc = fit_scaler(frame)
    data = torch.tensor(transform(frame, sc))
    for name, ref in C.RIDGE.items():
        enc_idx, dec_idx = col_idx(cols, C.CONFIGS[ref]["enc"]), col_idx(cols, C.CONFIGS[ref]["dec"])

        def flat(p):
            enc, dec, y = windows(data, p, enc_idx, dec_idx)
            return torch.cat([enc.flatten(1), dec.flatten(1)], 1).double().numpy(), y.double().numpy()

        (x_tr, y_tr), (x_va, _), (x_te, _) = flat(pos["train"]), flat(pos["val"]), flat(pos["test"])
        val_y = truth(frame, pos["val"])
        ridge, alpha = fit_ridge(x_tr, y_tr, x_va, lambda z: np.abs(inverse_flow(z, sc) - val_y).mean())
        preds["val"][name] = [inverse_flow(ridge.predict(x_va), sc)]
        preds["test"][name] = [inverse_flow(ridge.predict(x_te), sc)]
        print(f"  {name}: Ridge alpha={alpha:g}")

    seeds = {name: [0] for name in preds["test"]}
    scaled = {}
    for path in sorted(C.CKPT_DIR.glob("*_seed*.pt"), key=lambda p: (p.stem.rsplit("_seed", 1)[0],
                                                                      int(p.stem.rsplit("_seed", 1)[1]))):
        model, ck = load_checkpoint(path, device)
        seeds.setdefault(ck["config"], []).append(ck["seed"])
        key = ck["scaler"]["log1p"]
        if key not in scaled:
            scaled[key] = torch.tensor(transform(frame, ck["scaler"]), device=device)
        cfg = C.CONFIGS[ck["config"]]
        for s in preds:
            preds[s].setdefault(ck["config"], []).append(
                predict(model, scaled[key], pos[s], col_idx(cols, cfg["enc"]), col_idx(cols, cfg["dec"]), ck["scaler"]))
    # seed ensemble "<config>-ens": the mean of that configuration's forecasts over its seeds, hour by hour
    for s in preds:
        for name in [m for m in C.CONFIGS if len(preds[s].get(m, [])) > 1]:
            preds[s][name + "-ens"] = [np.mean(preds[s][name], axis=0)]
    return pos, preds, seeds


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def cmd_evaluate(args):
    frame, device = load_frame(), pick_device(args.device)
    pos, preds, seeds = collect_predictions(frame, device)
    out = C.RESULTS_DIR
    out.mkdir(exist_ok=True)
    info = {}
    for s in ("val", "test"):
        when = frame.index[pos[s]]
        info[s] = {"y": truth(frame, pos[s]), "daily": when.hour == 0, "when": when,
                   "hour": (when.hour.to_numpy()[:, None] + STEPS) % 24,
                   "rain": frame["precip_fut"].to_numpy()[pos[s][:, None] + STEPS] >= C.RAIN_MM}
    models = [m for m in ORDER if m in preds["test"]]

    # main tables: every model x both release modes
    def metric_table(s):
        rows = []
        for name in models:
            for mode, keep in (("hourly_rolling", slice(None)), ("daily_0000", info[s]["daily"])):
                per_seed = pd.DataFrame([metrics(info[s]["y"][keep], p[keep]) for p in preds[s][name]])
                row = {"model": name, "mode": mode, "n_forecasts": len(info[s]["y"][keep]), "n_seeds": len(per_seed)}
                for m in per_seed:
                    row[m], row[m + "_std"] = mean_std(per_seed[m])
                rows.append(row)
        return pd.DataFrame(rows)

    test_table = metric_table("test")
    test_table.to_csv(out / "metrics_test.csv", index=False, float_format="%.3f")
    pd.DataFrame([{"model": m, "seed": s, **metrics(info["test"]["y"], p)}
                  for m in models if m in seeds for s, p in zip(seeds[m], preds["test"][m])]
                 ).to_csv(out / "metrics_test_per_seed.csv", index=False, float_format="%.3f")
    val_table = metric_table("val")
    val_table.to_csv(out / "metrics_val.csv", index=False, float_format="%.3f")

    # final model: the seed ensemble with the lowest validation MAE (the test set plays no part in the choice)
    ens = [m for m in models if m.endswith("-ens")]
    val_mae, test_mae = (t[t["mode"] == "hourly_rolling"].set_index("model").MAE for t in (val_table, test_table))
    for m in ens:   # averaging forecasts cannot be worse than the average single model
        assert test_mae[m] <= test_mae[m[:-4]] + 1e-9, f"{m} is worse than the mean of its members"
    # V4 was added after the final model had been chosen, so it is not among the original candidates
    original = [m for m in ens if m != "V4-ens"]
    final = val_mae[original].idxmin() if original else None

    # ablation: change in test MAE when an input is removed from V2
    base = test_table[test_table.model == "V2"].set_index("mode")
    abl = test_table[test_table.model.isin(REMOVED)][["model", "mode", "n_seeds", "MAE", "MAE_std"]].copy()
    abl.insert(1, "removed_input", abl.model.map(REMOVED))
    abl["V2_MAE"], abl["V2_MAE_std"] = abl["mode"].map(base.MAE), abl["mode"].map(base.MAE_std)
    abl["delta_MAE"] = abl.MAE - abl.V2_MAE
    abl["delta_pct"] = 100 * abl.delta_MAE / abl.V2_MAE
    # standard error of the difference between two means over seeds
    abl["delta_se"] = np.sqrt(abl.MAE_std ** 2 / abl.n_seeds + abl.V2_MAE_std ** 2 / abl["mode"].map(base.n_seeds))
    abl.to_csv(out / "ablation.csv", index=False, float_format="%.3f")

    # per-cell absolute error on test, averaged over seeds: [forecasts, 24]
    test = info["test"]
    err = {m: np.mean([np.abs(p - test["y"]) for p in preds["test"][m]], axis=0) for m in models}

    rows = []
    for name in models:
        for cond, keep in (("rain", test["rain"]), ("dry", ~test["rain"])):
            mae, std = mean_std([np.abs(p - test["y"])[keep].mean() for p in preds["test"][name]])
            rows.append({"model": name, "condition": cond, "n_predictions": int(keep.sum()), "MAE": mae, "MAE_std": std})
    pd.DataFrame(rows).to_csv(out / "rain_vs_dry.csv", index=False, float_format="%.3f")

    by_step = pd.DataFrame({m: err[m].mean(0) for m in models}).T
    by_step.columns = [f"k{k}" for k in STEPS]
    by_step.to_csv(out / "horizon_mae.csv", index_label="model", float_format="%.3f")
    by_hour = pd.DataFrame({m: [err[m][test["hour"] == h].mean() for h in range(24)] for m in models}).T
    by_hour.columns = [f"h{h:02d}" for h in range(24)]
    am, pm = np.isin(test["hour"], [7, 8, 9]), np.isin(test["hour"], [16, 17, 18])
    for label, keep in (("am_peak_7_9", am), ("pm_peak_16_18", pm), ("off_peak", ~(am | pm))):
        by_hour[label] = [err[m][keep].mean() for m in models]
    by_hour.to_csv(out / "hourly_mae.csv", index_label="model", float_format="%.3f")

    # figures
    unit = "Test MAE (bikes and scooters per hour)"
    plot_lines(out / "horizon_mae.png", {m: by_step.loc[m].to_numpy() for m in ("B1", "B2", "V1", "V2", "V3")}, STEPS,
               "Forecast error by lead time (hourly rolling forecasts, test set)",
               "Lead time k (hours after the issue time)", unit, xticks=range(0, 24, 3))
    plot_lines(out / "hourly_mae.png", {m: by_hour.loc[m].to_numpy()[:24] for m in ("V1", "V2", "A-cal")}, range(24),
               "Forecast error by hour of day (hourly rolling forecasts, test set)", "Local hour of the target",
               unit, bands=[(7, 9, "AM peak"), (16, 18, "PM peak")], xticks=range(0, 24, 3))
    roll = abl[abl["mode"] == "hourly_rolling"].set_index("model").loc[list(REMOVED)]
    plot_bars(out / "ablation.png", list(roll.removed_input), roll.delta_MAE.to_numpy(), roll.delta_se.to_numpy(),
              "Change in test MAE when one input is removed from V2 (hourly rolling)",
              "Change in MAE vs V2 (per hour). Positive = worse without the input. Lines: +/- 1 standard error.")

    # example week: the 7 consecutive daily forecasts with the most daytime rain hours
    day_rows = np.flatnonzero(test["daily"])
    daytime = (STEPS >= 6) & (STEPS < 20)
    rain_hours = (test["rain"][day_rows] & daytime).sum(1)
    start = int(np.argmax(np.convolve(rain_hours, np.ones(7, dtype=int), "valid")))
    week = day_rows[start:start + 7]
    times = pd.date_range(test["when"][week[0]], periods=7 * C.HORIZON, freq="h")
    series = {"actual": test["y"][week].ravel(), "B1": preds["test"]["B1"][0][week].ravel(),
              "V1": preds["test"]["V1"][0][week].ravel(), "V2": preds["test"]["V2"][0][week].ravel()}
    plot_week(out / "example_week.png", times, series, test["rain"][week].ravel(),
              f"One test week: forecasts issued at 00:00 each day (LSTMs: seed {seeds['V2'][0]})")

    # demo input: the rainiest weekday of the test set
    weekday = test["when"][day_rows].day_of_week < 5
    demo_row = pos["test"][day_rows[np.argmax(np.where(weekday, rain_hours, -1))]]
    C.DEMO_DIR.mkdir(exist_ok=True)
    frame.iloc[demo_row - C.HIST:demo_row + C.HORIZON].to_csv(C.DEMO_DIR / "sample_input.csv", index_label="time",
                                                               float_format="%.6g")

    show = test_table[["model", "mode", "MAE", "MAE_std", "RMSE", "WAPE", "Bias"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    if final:
        print(f"final model (seed ensemble with the lowest validation MAE): {final}, "
              f"validation MAE {val_mae[final]:.2f}, test MAE {test_mae[final]:.2f}")
        if "V4-ens" in ens:
            print(f"with V4-ens (validation MAE {val_mae['V4-ens']:.2f}) as an extra candidate: {val_mae[ens].idxmin()}")
    print(f"results written to {out}")


def cmd_demo(args=None):
    """Forecast the 24 hours of demo/sample_input.csv with the V2 checkpoint."""
    ckpt = C.CKPT_DIR / "V2_seed0.pt"
    if not ckpt.exists():
        assert C.MODEL_URL, "checkpoints/V2_seed0.pt is missing and config.MODEL_URL is empty"
        C.CKPT_DIR.mkdir(exist_ok=True)
        urllib.request.urlretrieve(C.MODEL_URL, ckpt)
    window = pd.read_csv(C.DEMO_DIR / "sample_input.csv", index_col="time", parse_dates=True)
    future = window.iloc[C.HIST:]
    result = pd.DataFrame({"forecast_V2": forecast_window(window, ckpt).round(1),
                           "last_week_same_hour": window["flow"].to_numpy()[:C.HORIZON],
                           "actual": future["flow"].to_numpy(),
                           "forecast_precip_mm": future["precip_fut"].to_numpy(),
                           "forecast_temp_c": future["temp_fut"].to_numpy()}, index=future.index)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    result.to_csv(C.RESULTS_DIR / "demo_prediction.csv", index_label="time")
    plot_week(C.RESULTS_DIR / "demo_prediction.png", result.index,
              {"actual": result.actual, "B1": result.last_week_same_hour, "V2": result.forecast_V2},
              result.forecast_precip_mm.to_numpy() >= C.RAIN_MM,
              f"24-hour forecast issued at {future.index[0]:%Y-%m-%d %H:%M}")
    mae = lambda col: float(np.abs(result[col] - result.actual).mean())
    print(f"issue time {future.index[0]}: MAE V2 {mae('forecast_V2'):.1f}, "
          f"seasonal naive {mae('last_week_same_hour'):.1f} -> results/demo_prediction.csv, .png")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "tune", "train", "evaluate", "demo", "all"])
    parser.add_argument("--configs", nargs="+", default=list(C.CONFIGS), choices=list(C.CONFIGS))
    parser.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    parser.add_argument("--device", default=None, help="cuda / mps / cpu (default: best available)")
    args = parser.parse_args()
    steps = ["prepare", "train", "evaluate"] if args.command == "all" else [args.command]
    for step in steps:
        globals()[f"cmd_{step}"](args)


if __name__ == "__main__":
    main()
