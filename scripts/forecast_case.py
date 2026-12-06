"""Forecast the BIS of one VitalDB recording with the trained networks in `weights/`.

    python scripts/forecast_case.py 1223 [--horizon 60] [--seed 0] [--out forecast.csv]

For every 10-s origin the output holds the origin and target second, the forecast, the calibrated 95% interval and the
BIS observed at the target second (empty if it is missing). The recording is downloaded from VitalDB; no training data
or cached arrays are needed."""
import argparse
import csv

import _path  # noqa: F401
import numpy as np
import torch

from doa import config as C
from doa.features import load_case
from doa.models import build

WEIGHTS = C.ROOT / "weights"


def forecast(caseid, H=60, seed=0):
    """Rows (origin, target, forecast, lower, upper, observed) of one recording."""
    ck = torch.load(WEIGHTS / f"proposed_H{H}_s{seed}.pt", map_location="cpu", weights_only=True)
    net = build(ck["cfg"])
    net.load_state_dict(ck["state"])
    net.eval()
    stats = np.load(WEIGHTS / "stats_fixed.npz")
    offset = float(np.load(WEIGHTS / f"interval_offsets_H{H}.npz")["offs"][:, seed].mean())
    case = load_case(caseid)
    eeg = (case["eeg"] - stats["emu"]) / stats["esd"]
    num = (case["num"] - stats["nmu"]) / stats["nsd"]
    origins = np.arange(C.W, len(num) + 1, C.STRIDE)                 # the window of origin t holds the rows [t - 300, t)
    rows = origins[:, None] - C.W + np.arange(C.W)
    mean, sd = ck["scale"]
    out = []
    with torch.no_grad():
        for b in np.array_split(np.arange(len(origins)), max(1, len(origins) // 512)):
            x = [torch.from_numpy(a[rows[b]].astype(np.float32)) for a in (eeg, num)]
            y, _, q = net(*x)
            y, q = y.numpy() * sd + mean, q.numpy() * sd + mean
            lo, hi = np.clip(q.min(1) - offset, 0, 100), np.clip(q.max(1) + offset, 0, 100)
            for t, f, a, z in zip(origins[b], y, lo, hi):
                seen = case["bis"][t + H] if t + H < len(case["bis"]) else np.nan
                seen = seen if 0 <= seen <= 100 else np.nan
                out.append((int(t), int(t + H), float(f), float(a), float(z), float(seen)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("caseid", type=int)
    ap.add_argument("--horizon", type=int, default=60, choices=C.HORIZONS)
    ap.add_argument("--seed", type=int, default=0, choices=list(C.SEEDS))
    ap.add_argument("--out", default="forecast.csv")
    a = ap.parse_args()
    rows = forecast(a.caseid, a.horizon, a.seed)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["origin_s", "target_s", "forecast", "lower", "upper", "observed"])
        w.writerows([[t, u] + ["" if np.isnan(v) else f"{v:.2f}" for v in r] for t, u, *r in rows])
    seen = np.array([r[5] for r in rows])
    ok = ~np.isnan(seen)
    err = np.abs(np.array([r[2] for r in rows]) - seen)[ok]
    inside = ((seen >= np.array([r[3] for r in rows])) & (seen <= np.array([r[4] for r in rows])))[ok]
    print(f"case {a.caseid}, horizon {a.horizon} s: {len(rows):,} forecasts, MAE {err.mean():.2f} on {ok.sum():,} observed "
          f"targets, {100 * inside.mean():.1f}% inside the interval -> {a.out}")


if __name__ == "__main__":
    main()
