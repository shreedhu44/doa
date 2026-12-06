"""Signal quality of the 30-s and 120-s targets.

The window index is built with the quality rule applied to the 60-s target. This script counts how many targets of
each horizon pass the rule themselves, scores the saved test forecasts on that subset, and lists the test windows
that each horizon would select on its own target (runs/own_starts_test_H*.npy, used by
`analysis/frozen_inference.py --stage own`). Needs `analysis/signal_quality.py` and the main stage of
`scripts/train_networks.py` and `scripts/train_xgboost.py`. Writes results/target_quality.json.

    python analysis/target_quality.py"""
import json

import numpy as np

from _common import PHASES, SQI_FILE, case_spans, dump, load
from doa import config as C
from doa.data import cohort, load_arrays, phase_labels, subjects, targets
from doa.metrics import paired_difference, public

LABELS = PHASES + ("unclassified",)


def passes(q):
    return (q >= C.SQI_MIN) & (q <= 100)


def own_horizon_starts(d, sqi, cases, H):
    """Starts on the 10-s grid of the given cases whose target at horizon H is a valid BIS of sufficient quality."""
    cut, end = case_spans(d["CASE"])
    out = []
    for a, b, c in zip(cut, end, d["CASE"][cut].astype(int)):
        if c in cases and b - a > C.W + H:
            start = np.arange(a, b - C.W - H, C.STRIDE)
            t = start + C.W + H
            y, q = d["BIS"][t], np.asarray(sqi[t])
            out.append(start[(y >= 0) & (y <= 100) & passes(q)])
    return np.concatenate(out)


def test_sample(d, subj, sqi, H):
    """Saved forecasts of the fixed test sample, on all windows and on those whose own target passes the rule."""
    P = {}
    for k in ("proposed", "gru_bis", "xgb"):
        z, P[k] = load([f"{k}_H{H}_s{s}" for s in C.SEEDS])
    P["persistence"] = load([f"persistence_H{H}"])[1]
    y, case = z["y"].astype(float), z["case"]
    pat = np.array([subj[int(c)] for c in case])
    start = d["win_start"][z["idx"]]
    ok = passes(np.asarray(sqi[start + C.W + H]))
    phase = phase_labels(d, case, start, H)
    return {"windows": len(y), "passing_own_sqi": int(ok.sum()),
            "MAE_all": {k: float(np.abs(p - y).mean()) for k, p in P.items()},
            "MAE_passing": {k: float(np.abs(p[:, ok] - y[ok]).mean()) for k, p in P.items()},
            "MAE_failing": {k: float(np.abs(p[:, ~ok] - y[~ok]).mean()) for k, p in P.items()} if (~ok).sum() else None,
            "paired_passing": {k: paired_difference(y, pat, P["proposed"], P[k], mask=ok) for k in ("gru_bis", "xgb")},
            "paired_all": {k: paired_difference(y, pat, P["proposed"], P[k]) for k in ("gru_bis", "xgb")},
            "phase_all": {ph: int((phase == ph).sum()) for ph in LABELS},
            "phase_passing": {ph: int(((phase == ph) & ok).sum()) for ph in LABELS}}


def main():
    d, subj, table = load_arrays(), subjects(), cohort()
    sqi = np.load(SQI_FILE, mmap_mode="r")
    out = {}
    # check: the stored index is "valid BIS and sufficient quality 60 s after the window"
    k = np.random.RandomState(0).choice(len(d["win_start"]), 200000, replace=False)
    s = np.asarray(sqi[np.sort(d["win_start"][k] + C.W + C.BASE_H)])
    out["index_check"] = {"sqi_ge_50": float(np.mean(passes(s))), "sqi_missing": float(np.mean(s == 255))}
    test = {c for c, (_, p) in table.items() if p == "test"}
    for H in C.HORIZONS:
        r = {}
        for name, cases in (("test", test), ("all", set(table))):
            own = own_horizon_starts(d, sqi, cases, H)
            idx = np.where(np.isin(d["win_case"], list(cases)))[0]
            _, start, _ = targets(d, idx, H)
            q = np.asarray(sqi[start + C.W + H])
            r[name] = {"own_horizon_windows": len(own), "index_windows_with_valid_target": len(start),
                       "index_windows_passing_own_sqi": int(passes(q).sum()),
                       "in_both": int(np.isin(own, start).sum()), "own_only": int((~np.isin(own, start)).sum())}
            if name == "test":
                np.save(C.RUNS / f"own_starts_test_H{H}.npy", own)
        r["fixed_test_sample"] = test_sample(d, subj, sqi, H)
        out[str(H)] = r
        print(H, json.dumps(public(r), default=float)[:1800], flush=True)
    dump("target_quality.json", out)
    print(out["index_check"])


if __name__ == "__main__":
    main()
