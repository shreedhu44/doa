"""Lag of the forecasts on the complete test recordings.

For every recording and model, the forecast issued at origin t for t + H is compared with the observed BIS at
t - 1 + H - k for shifts k of 0-180 s; the shift with the lowest error is the lag of the forecast in that recording.
Shifts are counted from the last BIS value available at the origin (bin t - 1), so a forecast that only repeats this
value has a lag of exactly H. Needs `scripts/predict_streams.py` and
`analysis/signal_quality.py`. Writes results/lag.json.

    python analysis/lag.py"""
import numpy as np

from _common import SQI_FILE, dump
from doa import config as C
from doa.data import load_arrays

SHIFTS = np.arange(0, 190, 10)
MODELS = ("proposed", "xgb", "gru_bis")
MIN_PAIRS = 30             # a shift needs this many valid observations in a recording


def shift_errors(forecast, t, same_case, bis, ok):
    """MAE between the forecasts (seeds, origins) for the rows t and the BIS observed k s earlier, for every shift."""
    mae, n = [], []
    for k in SHIFTS:
        row = np.minimum(t - k, len(bis) - 1)
        valid = same_case & (t - k < len(bis)) & ok[row]
        n.append(int(valid.sum()))
        mae.append(np.abs(forecast[:, valid] - bis[row][valid]).mean(1).mean() if valid.sum() >= MIN_PAIRS else np.nan)
    return np.array(mae), np.array(n)


def model_lag(d, P, target, case, bis, ok, H):
    border = np.r_[0, np.flatnonzero(np.diff(case)) + 1, len(case)]
    best, curve_sum, curve_n = [], np.zeros(len(SHIFTS)), np.zeros(len(SHIFTS))
    for a, b in zip(border[:-1], border[1:]):
        t = target[a:b]
        same_case = d["CASE"][np.minimum(t, len(bis) - 1)] == case[a]
        mae, n = shift_errors(P[:, a:b], t, same_case, bis, ok)
        if not np.isnan(mae).any():
            best.append(SHIFTS[int(np.argmin(mae))])
            curve_sum += mae * n
            curve_n += n
    best = np.array(best)
    return {"cases": len(best), "median": float(np.median(best)), "iqr": np.percentile(best, [25, 75]).tolist(),
            "p10_p90": np.percentile(best, [10, 90]).tolist(), "share_below_H": float(np.mean(best < H)),
            "share_at_least_H": float(np.mean(best >= H)),
            "pooled_curve": dict(zip(SHIFTS.tolist(), (curve_sum / curve_n).round(3).tolist())),
            "hist": {int(k): int((best == k).sum()) for k in SHIFTS}}


def main():
    d = load_arrays()
    sqi = np.asarray(np.load(SQI_FILE, mmap_mode="r"))
    bis = d["BIS"].astype(float)
    ok = (bis >= 0) & (bis <= 100) & (sqi >= C.SQI_MIN) & (sqi <= 100)
    z = np.load(C.RUNS / "stream_index.npz")
    test = z["part"] == 1
    start, case = z["start"][test], z["case"][test]
    out = {}
    for H in C.HORIZONS:
        r = {}
        for name in MODELS:
            P = np.load(C.RUNS / f"stream_{name}_H{H}.npz")["yp"][:, test].astype(float)
            r[name] = model_lag(d, P, start + C.W - 1 + H, case, bis, ok, H)
        out[str(H)] = r
        print(H, {k: (v["cases"], v["median"], v["iqr"], v["p10_p90"], round(v["share_below_H"], 3))
                  for k, v in r.items()})
        print("   pooled proposed", r["proposed"]["pooled_curve"])
        print("   pooled xgb", r["xgb"]["pooled_curve"])
    dump("lag.json", out)


if __name__ == "__main__":
    main()
