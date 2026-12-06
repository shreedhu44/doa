"""Accuracy and interval coverage on test windows whose recorded inputs are degraded (nothing is simulated).

A window counts as degraded if, at its end, the BIS input did not change for 30 s, the signal quality was below 50
or no valid BIS was recorded for at least 30 of the last 60 s, or the EEG power left the 0.5-99.5% range of the
training cases. Needs `analysis/signal_quality.py`, `analysis/intervals.py` (offsets calibrated on independent
patients) and the forecasts of `scripts/predict_streams.py`, `scripts/train_networks.py` and
`scripts/train_xgboost.py` (main stage). Writes results/natural_gaps.json.

    python analysis/natural_gaps.py"""
import numpy as np

from _common import SQI_FILE, ci, dump, load
from doa import config as C
from doa.data import cohort, load_arrays, subjects
from doa.metrics import paired_difference

MIN_WINDOWS = 300          # smallest stratum for which the paired difference is reported


def eeg_power_range(d, power):
    """0.5 and 99.5 percentiles of the EEG log power in a million random seconds, training cases only."""
    train = [c for c, (_, p) in cohort().items() if p == "train"]
    rows = np.sort(np.random.RandomState(0).choice(len(d["CASE"]), 1_000_000, replace=False))
    p = power[rows][np.isin(d["CASE"][rows], train)]
    return np.percentile(p[p > -18], [0.5, 99.5])


def strata(d, sqi, bis_input, power, power_range, start):
    last60 = start[:, None] + np.arange(C.W - 60, C.W)
    b = bis_input[last60[:, 30:]]
    frozen = (b == b[:, :1]).all(1)
    q = sqi[last60]
    low_quality = ((q < C.SQI_MIN) | (q > 100)).sum(1) >= 30
    raw = d["BIS"][last60]
    no_bis = (np.isnan(raw) | (raw < 0) | (raw > 100)).sum(1) >= 30
    e = power[last60]
    eeg = ((e < power_range[0]) | (e > power_range[1])).any(1)
    degraded = frozen | low_quality | no_bis | eeg
    return {"all": np.ones(len(start), bool), "BIS input unchanged >= 30 s": frozen,
            "SQI < 50 for >= 30 of last 60 s": low_quality, "no valid BIS for >= 30 of last 60 s": no_bis,
            "EEG power outside training range": eeg, "any of these": degraded, "none of these": ~degraded}


def main():
    d, subj = load_arrays(), subjects()
    sqi = np.asarray(np.load(SQI_FILE, mmap_mode="r"))
    bis_input, power = np.asarray(d["NUM"][:, 0]), np.asarray(d["EEG"][:, 6])
    power_range = eeg_power_range(d, power)
    out = {}
    for H in C.HORIZONS:
        z = np.load(C.RUNS / f"interval_proposed_H{H}.npz")
        y, case, start = z["y"].astype(float), z["case"], z["start"]
        pat = np.array([subj[int(c)] for c in case])
        inv = np.unique(pat, return_inverse=True)[1]
        o = np.load(C.RUNS / f"interval_offsets_H{H}.npz")
        side = o["half"][np.searchsorted(o["patients"], pat)]
        offset = o["offs"][1 - side].T          # (seeds, windows): the offset calibrated on the other half
        Q = z["qtest"].astype(float)
        P = {"proposed": z["test"].astype(float)}
        for k in ("xgb", "gru_bis"):
            P[k] = load([f"{k}_H{H}_s{s}" for s in C.SEEDS])[1]
        lo, hi = np.clip(Q.min(-1) - offset, 0, 100), np.clip(Q.max(-1) + offset, 0, 100)
        hit, width = ((y >= lo) & (y <= hi)).mean(0), (hi - lo).mean(0)
        out[str(H)] = {}
        for k, m in strata(d, sqi, bis_input, power, power_range, start).items():
            enough = m.sum() > MIN_WINDOWS
            out[str(H)][k] = {
                "windows": int(m.sum()), "patients": int(len(np.unique(inv[m]))),
                "MAE": {a: float(np.abs(p[:, m] - y[m]).mean()) for a, p in P.items()},
                "coverage": float(hit[m].mean()), "width": float(width[m].mean()),
                "proposed - xgb": paired_difference(y, pat, P["proposed"], P["xgb"], mask=m) if enough else None}
        print(H)
        for k, v in out[str(H)].items():
            print("  ", k, v["windows"], v["patients"], {a: round(b, 2) for a, b in v["MAE"].items()},
                  "cov", round(100 * v["coverage"], 1), "width", round(v["width"], 1),
                  ci(v["proposed - xgb"], 2) if v["proposed - xgb"] else "")
    dump("natural_gaps.json", out)


if __name__ == "__main__":
    main()
