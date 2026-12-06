"""Fixed split: recurrent, convolutional and boosted models on the same inputs.

Compares the models trained on the BIS, EEG and drug inputs of the proposed model with those trained on all inputs,
adds the proposed model with clipped inputs (sensitivity analysis), and collects parameter counts, training times
and tuned settings. Models whose forecasts are not found are skipped. Needs the main, compact and clip stages of
`scripts/train_networks.py`, the main and compact stages of `scripts/train_xgboost.py` and
`analysis/cohort_flow.py` (data/case_groups.csv). Writes results/same_input.json.

    python analysis/same_input.py"""
import json

import numpy as np

from _common import PHASES, ci, drug_groups, dump, load
from doa import config as C
from doa.data import load_arrays, phase_labels, subjects
from doa.metrics import paired_difference

MODELS = {       # name in the results: tag of the runs
    "proposed": "proposed", "gru_nogaps": "gru_nogaps", "gru_all": "gru_all", "anesnet_all": "anesnet",
    "anesnet_compact": "anesnet_compact", "xgb_all": "xgb", "xgb_compact": "xgb_compact",
    "transformer": "transformer", "clip_proposed": "clip_proposed", "gru_bis": "gru_bis",
}
SAME_INPUT_PAIRS = (("gru_nogaps", "anesnet_compact"), ("gru_nogaps", "xgb_compact"),
                    ("anesnet_compact", "anesnet_all"), ("xgb_compact", "xgb_all"), ("gru_nogaps", "gru_all"),
                    ("clip_proposed", "xgb_all"), ("clip_proposed", "gru_bis"))
PHASE_BASELINES = ("anesnet_compact", "xgb_compact", "anesnet_all", "xgb_all", "gru_bis")
PROPOFOL_BASELINES = ("anesnet_compact", "xgb_compact", "xgb_all", "gru_bis")
TUNED = ("gru", "bis", "transformer", "anesnet", "anesnet_compact", "xgb", "xgb_compact")


def read(name):
    with open(C.RUNS / name) as f:
        return json.load(f)


def mean_rmse(y, P):
    return float(np.mean([np.sqrt(np.mean((p - y) ** 2)) for p in P]))


def training_summaries(H):
    """Parameter count and mean training time of the networks whose run summaries exist."""
    params, seconds = {}, {}
    for k, tag in MODELS.items():
        if tag.startswith("xgb") or not (C.RUNS / f"{tag}_H{H}_s0.json").exists():
            continue
        params[k] = read(f"{tag}_H{H}_s0.json").get("params")
        seconds[k] = float(np.mean([read(f"{tag}_H{H}_s{s}.json").get("seconds", np.nan) for s in C.SEEDS
                                    if (C.RUNS / f"{tag}_H{H}_s{s}.json").exists()]))
    return params, seconds


def horizon(d, subj, groups, H):
    P = {}
    for k, tag in MODELS.items():
        try:
            P[k] = load([f"{tag}_H{H}_s{s}" for s in C.SEEDS])[1]
        except FileNotFoundError:
            print("missing", k, H)
    z = np.load(C.RUNS / f"proposed_H{H}_s0.npz")
    y, case = z["y"].astype(float), z["case"]
    pat = np.array([subj[int(c)] for c in case])
    ppf = np.array([groups[int(c)][0] for c in case])
    phase = phase_labels(d, case, d["win_start"][z["idx"]], H)

    def versus(names, mask=None):
        return {f"proposed - {k}": paired_difference(y, pat, P["proposed"], P[k], mask=mask) for k in names if k in P}

    r = {"MAE": {k: float(np.mean(np.abs(p - y))) for k, p in P.items()},
         "RMSE": {k: mean_rmse(y, p) for k, p in P.items()},
         "MAE_sd_seeds": {k: float(np.std(np.abs(p - y).mean(1))) for k, p in P.items()},
         "outside_0_100": {k: int(((p < 0) | (p > 100)).sum()) for k, p in P.items()},
         "MAE_outputs_clipped": {k: float(np.mean(np.abs(np.clip(p, 0, 100) - y))) for k, p in P.items()}}
    r["paired"] = versus([k for k in P if k != "proposed"])
    r["paired_same_input"] = {f"{a} - {b}": paired_difference(y, pat, P[a], P[b])
                              for a, b in SAME_INPUT_PAIRS if a in P and b in P}
    r["phase"] = {}
    for ph in PHASES:
        m = phase == ph
        r["phase"][ph] = {"windows": int(m.sum()),
                          "MAE": {k: float(np.mean(np.abs(p[:, m] - y[m]))) for k, p in P.items()},
                          "paired": versus(PHASE_BASELINES, m)}
    r["propofol"] = {name: versus(PROPOFOL_BASELINES, m) for name, m in (("with", ppf), ("without", ~ppf))}
    r["params"], r["seconds_per_run"] = training_summaries(H)
    return r


def main():
    d, subj, groups = load_arrays(), subjects(), drug_groups()
    out = {}
    for H in C.HORIZONS:
        r = out[str(H)] = horizon(d, subj, groups, H)
        print(f"H={H}", {k: round(v, 3) for k, v in r["MAE"].items()})
        print("   RMSE", {k: round(v, 3) for k, v in r["RMSE"].items()})
        print("   paired", {k: ci(v) for k, v in r["paired"].items()})
        print("   same input", {k: ci(v) for k, v in r["paired_same_input"].items()})
        print("   outside", r["outside_0_100"])
        print("   phase", {ph: {k: ci(x, 2) for k, x in v["paired"].items()} for ph, v in r["phase"].items()})
        print("   propofol", {g: {k: ci(x) for k, x in v.items()} for g, v in r["propofol"].items()})
    out["tuned"] = {k: read(f"tuned_{k}.json") for k in TUNED if (C.RUNS / f"tuned_{k}.json").exists()}
    print(out["tuned"])
    dump("same_input.json", out)


if __name__ == "__main__":
    main()
