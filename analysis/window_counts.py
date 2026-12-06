"""Window, case and patient counts by fold, horizon and phase, and accuracy by availability of propofol pump data.

Uses the saved test forecasts; nothing is retrained. Needs the main and cv stages of `scripts/train_networks.py` and
`scripts/train_xgboost.py`, and `analysis/cohort_flow.py` (data/case_groups.csv). Writes
results/window_counts.json and results/window_counts_by_fold_horizon_phase.csv.

    python analysis/window_counts.py"""
import csv

import numpy as np

from _common import PHASES, RESULTS, ci, drug_groups, dump, load
from doa import config as C
from doa.data import load_arrays, phase_labels, subjects
from doa.metrics import paired_difference

LABELS = PHASES + ("unclassified",)
FIXED_MODELS = ("proposed", "gru_nogaps", "gru_bis", "gru_bis_eeg", "gru_bis_drug", "xgb", "anesnet")
FIXED_PAIRS = (("proposed", "gru_bis"), ("proposed", "xgb"), ("gru_nogaps", "gru_bis"), ("gru_bis_drug", "gru_bis"),
               ("gru_bis_eeg", "gru_bis"), ("proposed", "persistence"))
CV_MODELS = ("proposed", "gru_bis", "xgb", "persistence")
MIN_WINDOWS = 200          # smallest phase stratum for which a paired difference is reported (fixed split)


def mae(p, y, m):
    return float(np.mean(np.abs(p[:, m] - y[m])))


def counts(case, pat, m):
    return {"windows": int(m.sum()), "cases": int(len(np.unique(case[m]))), "patients": int(len(np.unique(pat[m])))}


def fixed_split(d, subj, groups, H):
    P = {}
    for k in FIXED_MODELS:
        z, P[k] = load([f"{k}_H{H}_s{s}" for s in C.SEEDS])
    P["persistence"] = load([f"persistence_H{H}"])[1]
    y, case = z["y"].astype(float), z["case"]
    pat = np.array([subj[int(c)] for c in case])
    ppf = np.array([groups[int(c)][0] for c in case])
    phase = phase_labels(d, case, d["win_start"][z["idx"]], H)
    r = {}
    for name, m in (("propofol data", ppf), ("no propofol data", ~ppf)):
        r[name] = {**counts(case, pat, m), "MAE": {k: mae(p, y, m) for k, p in P.items()},
                   "paired": {f"{a} - {b}": paired_difference(y, pat, P[a], P[b], mask=m) for a, b in FIXED_PAIRS},
                   "phase": {}}
        for ph in PHASES:
            mp = m & (phase == ph)
            diff = paired_difference(y, pat, P["proposed"], P["gru_bis"], mask=mp) if mp.sum() > MIN_WINDOWS else None
            r[name]["phase"][ph] = {"windows": int(mp.sum()), "proposed - gru_bis": diff}
    r["phase_counts"] = {ph: int((phase == ph).sum()) for ph in LABELS}
    return r


def cross_validation(d, subj, groups, H, rows):
    """Pooled test folds; appends one row per fold and phase to `rows`."""
    Z = {k: [np.load(C.RUNS / f"cv_{k}_f{f}_H{H}.npz") for f in range(C.FOLDS)] for k in CV_MODELS}

    def cat(key):
        return np.concatenate([z[key] for z in Z["proposed"]])

    y, case, idx = cat("y").astype(float), cat("case"), cat("idx")
    fold = np.concatenate([np.full(len(z["y"]), f) for f, z in enumerate(Z["proposed"])])
    pat = np.array([subj[int(c)] for c in case])
    ppf = np.array([groups[int(c)][0] for c in case])
    P = {k: np.concatenate([z["yp"].astype(float) for z in v])[None] for k, v in Z.items()}
    phase = phase_labels(d, case, d["win_start"][idx], H)
    r = {"phase_counts": {ph: int((phase == ph).sum()) for ph in LABELS},
         "unclassified_cases": int(len(np.unique(case[phase == "unclassified"]))), "windows": len(y)}
    for f in range(C.FOLDS):
        for ph in LABELS:
            m = (fold == f) & (phase == ph)
            rows.append([H, f, ph, len(np.unique(case[m])), len(np.unique(pat[m])), int(m.sum())])
    for name, m in (("propofol data", ppf), ("no propofol data", ~ppf)):
        r[name] = {**counts(case, pat, m), "MAE": {k: mae(p, y, m) for k, p in P.items()},
                   "paired": {f"proposed - {b}": paired_difference(y, pat, P["proposed"], P[b], mask=m)
                              for b in ("gru_bis", "xgb", "persistence")},
                   "phase": {}}
        for ph in PHASES:
            mp = m & (phase == ph)
            r[name]["phase"][ph] = {
                "windows": int(mp.sum()), "MAE": {k: mae(p, y, mp) for k, p in P.items()},
                "paired": {f"proposed - {b}": paired_difference(y, pat, P["proposed"], P[b], mask=mp)
                           for b in ("gru_bis", "xgb")}}
    return r


def report(out):
    for part in ("fixed", "cv"):
        for H in C.HORIZONS:
            r = out[part][str(H)]
            print(part, H, r["phase_counts"], r.get("unclassified_cases"))
            for g in ("propofol data", "no propofol data"):
                q = r[g]
                print("  ", g, q["windows"], q["cases"], {k: round(v, 3) for k, v in q["MAE"].items()})
                print("     ", {k: ci(v) for k, v in q["paired"].items()})
                for ph, v in q["phase"].items():
                    if part == "fixed":
                        text = ci(v["proposed - gru_bis"]) if v["proposed - gru_bis"] else "-"
                    else:
                        text = {k: ci(x, 2) for k, x in v["paired"].items()}
                    print("     ", ph, v["windows"], text)


def main():
    d, subj, groups = load_arrays(), subjects(), drug_groups()
    out, rows = {"fixed": {}, "cv": {}}, []
    for H in C.HORIZONS:
        out["fixed"][str(H)] = fixed_split(d, subj, groups, H)
        out["cv"][str(H)] = cross_validation(d, subj, groups, H, rows)
    dump("window_counts.json", out)
    with open(RESULTS / "window_counts_by_fold_horizon_phase.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["horizon_s", "fold", "phase", "cases", "patients", "windows"])
        w.writerows(rows)
    report(out)


if __name__ == "__main__":
    main()
