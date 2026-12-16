"""Data loading, time alignment, sample construction, metrics, self-check, plots."""
import json

import numpy as np
import pandas as pd
import torch

import config as C

_WX_SOURCE = {"temp": "temperature_2m", "wind": "wind_speed_10m", "precip": "precipitation"}


# ---- data -------------------------------------------------------------------
def _load_weather():
    """Open-Meteo Previous Runs (UTC) -> hourly frame on Seattle wall-clock time."""
    wx = pd.DataFrame(json.loads(C.WEATHER_JSON.read_text())["hourly"])
    wx.index = pd.DatetimeIndex(wx.pop("time")).tz_localize("UTC").tz_convert(C.TZ).tz_localize(None)
    wx = wx.groupby(level=0).mean()     # DST end: the repeated local hour -> mean
    # DST start: the skipped local hour -> linear interpolation
    return wx.reindex(pd.date_range(wx.index[0], wx.index[-1], freq="h")).interpolate()


def load_frame():
    """One row per local hour of the study period, raw units, no missing values."""
    idx = pd.date_range(C.STUDY_START, C.STUDY_END, freq="h")
    flow = pd.read_csv(C.FLOW_CSV, usecols=[0, 1], header=0, names=["time", "flow"])
    flow.index = pd.to_datetime(flow.pop("time"), format="%m/%d/%Y %I:%M:%S %p")
    flow = flow["flow"].sort_index().loc[C.STUDY_START:C.STUDY_END]
    assert flow.index.is_unique, "duplicate timestamps in the flow data"
    # The only gaps are the non-existent 02:00 on the three DST-start days. Carry the previous
    # hour forward: interpolating would put part of the 03:00 count into an earlier row.
    frame = pd.DataFrame({"flow": flow.reindex(idx).ffill()})

    frame["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    frame["dow_sin"] = np.sin(2 * np.pi * idx.day_of_week / 7)
    frame["dow_cos"] = np.cos(2 * np.pi * idx.day_of_week / 7)

    wx = _load_weather()
    for name, source in _WX_SOURCE.items():
        # The counter stamps the START of each hour; Open-Meteo precipitation is the sum
        # of the hour BEFORE its timestamp, so flow hour t pairs with precipitation at t+1.
        shift = -1 if name == "precip" else 0
        frame[f"{name}_hist"] = wx[f"{source}_previous_day1"].shift(shift).reindex(idx)
        frame[f"{name}_fut"] = wx[f"{source}_previous_day2"].shift(shift).reindex(idx)
    assert not frame.isna().any().any(), "missing values in the study period"
    return frame


def issue_positions(index, split):
    """Row numbers of every issue time T in a split."""
    start, end = C.SPLITS[split]
    return index.get_indexer(index[(index >= start) & (index <= end)])


# ---- normalisation ----------------------------------------------------------
def _pre(frame, log1p):
    if not log1p:
        return frame
    out = frame.copy()
    out["flow"] = np.log1p(out["flow"])
    return out


def fit_scaler(frame, log1p=False):
    """z-score statistics from the training period only (rows up to NORM_END)."""
    x = _pre(frame, log1p).loc[:C.NORM_END]
    return {"cols": list(frame.columns), "mean": x.mean().tolist(), "std": x.std().tolist(), "log1p": bool(log1p)}


def transform(frame, sc):
    x = _pre(frame[sc["cols"]], sc["log1p"]).to_numpy(dtype=np.float64)
    return ((x - np.array(sc["mean"])) / np.array(sc["std"])).astype(np.float32)


def inverse_flow(z, sc):
    """Normalised flow -> counts (never negative)."""
    i = sc["cols"].index("flow")
    y = np.asarray(z, dtype=np.float64) * sc["std"][i] + sc["mean"][i]
    return np.clip(np.expm1(y) if sc["log1p"] else y, 0, None)


# ---- samples ----------------------------------------------------------------
def windows(data, pos, enc_idx, dec_idx, flow_idx=0):
    """data [N, F] tensor, pos = issue rows.
    Returns encoder inputs [M, HIST, E] (rows T-168 .. T-1), decoder inputs
    [M, HORIZON, D] (rows T .. T+23) and targets [M, HORIZON] (flow at T .. T+23).
    Without decoder features (V4) the decoder input is a constant zero, [M, HORIZON, 1]."""
    pos = torch.as_tensor(pos, device=data.device)
    enc = data[pos[:, None] + torch.arange(-C.HIST, 0, device=data.device)][:, :, enc_idx]
    fut = data[pos[:, None] + torch.arange(C.HORIZON, device=data.device)]
    dec = fut[:, :, dec_idx] if len(dec_idx) else enc.new_zeros((len(enc), C.HORIZON, 1))
    return enc, dec, fut[:, :, flow_idx]


def metrics(y, p):
    e = p - y
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()), "WAPE": 100 * np.abs(e).sum() / y.sum(),
            "Bias": e.mean()}   # Bias < 0 means the model under-predicts


# ---- self-check -------------------------------------------------------------
def selfcheck(frame):
    """Fails loudly if a sample could see information it would not have at issue time."""
    idx, cols = frame.index, list(frame.columns)
    pos = {s: issue_positions(idx, s) for s in C.SPLITS}

    # 1. splits: complete windows, chronological, no target shared between splits
    assert pos["train"][0] >= C.HIST and pos["test"][-1] + C.HORIZON == len(frame)
    assert pos["train"][-1] + C.HORIZON <= pos["val"][0] and pos["val"][-1] + C.HORIZON <= pos["test"][0]
    assert idx[pos["train"][-1] + C.HORIZON - 1] <= pd.Timestamp(C.NORM_END) < idx[pos["val"][0]]

    # 2. feature roles: the decoder only ever gets calendar + >=48h-old forecasts
    for name, cfg in C.CONFIGS.items():
        assert cfg["enc"][0] == "flow" and set(cfg["enc"][1:]) <= {f"{v}_hist" for v in C.WX} | set(C.CAL), name
        assert (cfg["dec"] or name == "V4") and set(cfg["dec"]) <= {f"{v}_fut" for v in C.WX} | set(C.CAL), name

    # 3. window alignment, checked on raw values
    data = torch.tensor(frame.to_numpy(dtype=np.float64))
    p = pos["test"][:: len(pos["test"]) // 40]
    enc, dec, y = windows(data, p, [cols.index("flow"), cols.index("temp_hist")], [cols.index("precip_fut")])
    f = frame["flow"].to_numpy()
    assert np.array_equal(enc[:, 0, 0], f[p - C.HIST]) and np.array_equal(enc[:, -1, 0], f[p - 1])
    assert np.array_equal(y[:, 0], f[p]) and np.array_equal(y[:, -1], f[p + C.HORIZON - 1])
    assert np.array_equal(dec[:, 0, 0], frame["precip_fut"].to_numpy()[p])

    # 4. poison test: hide everything observed at or after T; encoder inputs must be unaffected
    t = int(p[len(p) // 2])
    poisoned = frame.to_numpy(dtype=np.float64).copy()
    poisoned[t:, [cols.index(c) for c in cols if c == "flow" or c.endswith("_hist")]] = np.nan
    enc_p, _, _ = windows(torch.tensor(poisoned), [t], [cols.index(c) for c in C.CONFIGS["V2"]["enc"]], [0])
    assert not torch.isnan(enc_p).any(), "encoder window reaches past the issue time"

    # 5. weather alignment against the raw file, computed independently in UTC
    raw = pd.DataFrame(json.loads(C.WEATHER_JSON.read_text())["hourly"]).set_index("time")
    for when in ("2024-07-15 08:00", "2025-01-10 17:00", "2026-06-03 23:00"):
        utc = pd.Timestamp(when).tz_localize(C.TZ).tz_convert("UTC")
        key, key_next = utc.strftime("%Y-%m-%dT%H:%M"), (utc + pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M")
        row = frame.loc[when]
        assert row["temp_hist"] == raw.at[key, "temperature_2m_previous_day1"]
        assert row["wind_fut"] == raw.at[key, "wind_speed_10m_previous_day2"]
        assert row["precip_fut"] == raw.at[key_next, "precipitation_previous_day2"]
        assert row["precip_hist"] == raw.at[key_next, "precipitation_previous_day1"]

    # 6. normalisation ignores everything after the training period
    later = frame.copy()
    later.loc[later.index > C.NORM_END] *= 10
    assert fit_scaler(frame) == fit_scaler(later), "scaler uses validation/test rows"

    # 7. the skipped 02:00 on DST-start days has no count; its filled value may only use earlier hours
    skipped = np.flatnonzero(pd.Series(idx).dt.tz_localize(C.TZ, nonexistent="NaT", ambiguous="NaT").isna()
                             & (idx.hour == 2))
    assert len(skipped) == 3 and np.array_equal(f[skipped], f[skipped - 1]), "DST gap filled from a later hour"

    # 8. V4 (traffic only): the encoder gets past flow and nothing else, the decoder gets only zeros
    from model import Seq2Seq
    sc = fit_scaler(frame)
    z = torch.tensor(transform(frame, sc))
    v4_enc, v4_dec = ([cols.index(c) for c in C.CONFIGS["V4"][side]] for side in ("enc", "dec"))
    assert v4_enc == [cols.index("flow")] and v4_dec == [], "V4 must use flow only"
    enc, dec, y = windows(z, p, v4_enc, v4_dec)
    assert enc.shape == (len(p), C.HIST, 1) and y.shape == (len(p), C.HORIZON)
    assert dec.shape == (len(p), C.HORIZON, 1), f"V4 decoder input has shape {tuple(dec.shape)}"
    assert not dec.any() and dec.dtype == enc.dtype and dec.device == enc.device, "V4 decoder input must be zeros"
    flow_z = z[:, cols.index("flow")].numpy()
    assert np.array_equal(enc[:, 0, 0], flow_z[p - C.HIST]) and np.array_equal(enc[:, -1, 0], flow_z[p - 1])
    assert np.array_equal(y[:, 0], flow_z[p]) and np.array_equal(y[:, -1], flow_z[p + C.HORIZON - 1])
    for name in ("V1", "V2", "V3"):     # same targets as the other models at the same issue times
        other = windows(z, p, *([cols.index(c) for c in C.CONFIGS[name][side]] for side in ("enc", "dec")))
        assert torch.equal(other[2], y), name
    # poison test: hide every calendar and weather value, and all flow from T on; V4 inputs must be unaffected
    hidden = z.clone()
    hidden[:, [i for i, c in enumerate(cols) if c != "flow"]] = np.nan
    hidden[t:] = np.nan
    enc_h, dec_h, _ = windows(hidden, [t], v4_enc, v4_dec)
    enc_t, dec_t, _ = windows(z, [t], v4_enc, v4_dec)
    assert torch.equal(enc_h, enc_t) and torch.equal(dec_h, dec_t), "V4 sees calendar, weather or future flow"
    with torch.no_grad():
        out = Seq2Seq(len(v4_enc), len(v4_dec))(enc, dec)
    assert out.shape == (len(p), C.HORIZON) and torch.isfinite(out).all(), "V4 forward pass"
    return {s: len(v) for s, v in pos.items()}


# ---- plots ------------------------------------------------------------------
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"V2": "#257de0", "V1": "#f47230", "V3": "#00b894", "B2": "#f2a600", "A-cal": "#6a4ce2", "B1": "#8c8c8c",
          "actual": INK}
LABELS = {"B1": "B1 seasonal naive", "B2": "B2 Ridge + weather", "V1": "V1 LSTM, no weather",
          "V2": "V2 LSTM + weather", "V3": "V3 LSTM, past weather only", "A-cal": "A-cal LSTM, no calendar",
          "actual": "Actual count"}


def _axes(title, xlabel, ylabel, figsize=(8, 4.4), grid="y"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    fig.suptitle(title, x=0.012, y=0.985, ha="left", va="top", color=INK, fontsize=11.5, fontweight="bold")
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9.5)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9.5)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    return fig, ax


def _finish(fig, ax, path, legend=True):
    import matplotlib.pyplot as plt
    if legend:
        ax.legend(frameon=False, fontsize=9, labelcolor=INK, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


def plot_lines(path, series, x, title, xlabel, ylabel, bands=(), xticks=None):
    """series: {model: values}. bands: (first_x, last_x, label) shaded ranges."""
    fig, ax = _axes(title, xlabel, ylabel)
    for lo, hi, label in bands:
        ax.axvspan(lo - 0.5, hi + 0.5, color=INK, alpha=0.06, linewidth=0)
        ax.text((lo + hi) / 2, 1.01, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                color=MUTED, fontsize=8.5)
    for name, values in series.items():
        ax.plot(x, values, color=COLORS[name], linewidth=2, solid_capstyle="round", label=LABELS[name])
    if xticks is not None:
        ax.set_xticks(xticks)
    _finish(fig, ax, path)


def plot_bars(path, labels, values, errors, title, xlabel):
    """Horizontal bars for one measure (ablation deltas), value at each tip."""
    fig, ax = _axes(title, xlabel, "", figsize=(8, 3.8), grid="x")
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=0.5, color=COLORS["V2"], xerr=errors,
            error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 0})
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", labelcolor=INK)
    pad = 0.02 * (ax.get_xlim()[1] - ax.get_xlim()[0])
    for yi, v, e in zip(y, values, errors):
        ax.text(v + np.sign(v) * (e + pad), yi, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right",
                color=INK, fontsize=9)
    ax.margins(x=0.12)
    _finish(fig, ax, path, legend=False)


def plot_week(path, times, series, rain, title):
    """Forecast vs actual over consecutive days; hours with forecast rain are shaded."""
    import matplotlib.dates as mdates
    fig, ax = _axes(title, "", "Bikes and scooters per hour", figsize=(10, 4.4))
    times = pd.DatetimeIndex(times)
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(rain, dtype=int), 0]))   # run starts, run ends (exclusive)
    for n, (a, b) in enumerate(zip(edges[::2], edges[1::2])):
        ax.axvspan(times[a], times[a] + pd.Timedelta(hours=int(b - a)), color=INK, alpha=0.07, linewidth=0,
                   label=f"Forecast rain (>= {C.RAIN_MM} mm/h)" if n == 0 else None)
    for name, values in series.items():
        ax.plot(times, values, color=COLORS[name], linewidth=2 if name in ("actual", "V2") else 1.5,
                solid_capstyle="round", label=LABELS[name])
    ax.set_ylim(bottom=0)
    if len(times) > 48:
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %b %d"))
    else:
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    _finish(fig, ax, path)
