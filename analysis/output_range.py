"""Forecasts outside the 0-100 range of the index.

Lists the windows of the cross-validated adapted AnesNet with a forecast outside 0-100 together with their largest
standardized input, and reports the accuracy of every model with and without clipping the forecasts to 0-100.
Where the nested stage has been run, the forecasts of the AnesNet selected in every fold are counted as well.
Needs the main and cv stages of `scripts/train_networks.py` and `scripts/train_xgboost.py`. Writes
results/output_range.json.

    python analysis/output_range.py"""
import collections
import json

import numpy as np

from _common import ci, dump, load
from doa import config as C
from doa.data import load_arrays, subjects
from doa.metrics import paired_difference

FIXED_MODELS = ("proposed", "gru_bis", "gru_all", "transformer", "mlp", "anesnet", "xgb", "xgb_default")
CV_MODELS = ("proposed", "gru_bis", "anesnet", "xgb", "persistence")


def outside(p):
    return (p < 0) | (p > 100)


def far_outside(e):
    return e["pred"] < -50 or e["pred"] > 150


def fold_stats(f):
    z = np.load(C.RUNS / f"stats_fold{f}.npz")
    return {k: z[k] for k in z.files}


def numeric_z(d, start, stats):
    """Standardized numeric channels of the window that begins at row `start`."""
    return (np.asarray(d["NUM"][start:start + C.W]) - stats["nmu"]) / stats["nsd"]


def extreme_windows(d, H):
    """One record per cross-validation window whose AnesNet forecast leaves 0-100."""
    found = []
    for f in range(C.FOLDS):
        z = np.load(C.RUNS / f"cv_anesnet_f{f}_H{H}.npz")
        p = z["yp"].astype(float)
        m = outside(p)
        if not m.any():
            continue
        stats = fold_stats(f)
        for s, c, v, y in zip(d["win_start"][z["idx"][m]], z["case"][m], p[m], z["y"][m]):
            w = numeric_z(d, s, stats)
            e = (np.asarray(d["EEG"][s:s + C.W]) - stats["emu"]) / stats["esd"]
            k = int(np.argmax(np.abs(w).max(0)))
            found.append({"fold": f, "case": int(c), "pred": float(v), "y": float(y),
                          "max_abs_z_num": float(np.abs(w).max()), "channel": C.NUM_CHANNELS[k],
                          "raw_max": float(np.asarray(d["NUM"][s:s + C.W, k]).max()),
                          "max_abs_z_eeg": float(np.abs(e).max())})
    return found


def extreme_summary(d, H):
    found = extreme_windows(d, H)
    far = [e for e in found if far_outside(e)]
    near_z = [e["max_abs_z_num"] for e in found if not far_outside(e)]
    far_z = [e["max_abs_z_num"] for e in far]
    r = {"n_outside": len(found), "n_beyond_150": len(far), "cases_beyond_150": sorted({e["case"] for e in far}),
         "channels_beyond_150": sorted({e["channel"] for e in far}),
         "z_beyond_150": [min(far_z), max(far_z)] if far else None,
         "raw_max_beyond_150": sorted({round(e["raw_max"], 1) for e in far})[-5:],
         "median_max_abs_z_other": float(np.median(near_z)) if len(found) > len(far) else None,
         "examples": sorted(found, key=lambda e: -abs(e["pred"]))[:6]}
    # for reference: the largest |z| of ordinary test windows (every 200th window of the first fold)
    z, stats = np.load(C.RUNS / f"cv_anesnet_f0_H{H}.npz"), fold_stats(0)
    largest = [np.abs(numeric_z(d, s, stats)).max() for s in d["win_start"][z["idx"][::200]]]
    r["reference_max_abs_z_p50_p99"] = np.percentile(largest, [50, 99]).tolist()
    return r


def range_and_error(p, y):
    return {"outside": int(outside(p).sum()), "min": float(p.min()), "max": float(p.max()),
            "MAE": float(np.abs(p - y).mean()), "MAE_clipped": float(np.abs(np.clip(p, 0, 100) - y).mean())}


def clip_fixed(H):
    r = {}
    for k in FIXED_MODELS:
        z, P = load([f"{k}_H{H}_s{s}" for s in C.SEEDS])
        r[k] = range_and_error(P, z["y"].astype(float))
    return r


def clip_cv(subj, H):
    Z = {k: [np.load(C.RUNS / f"cv_{k}_f{f}_H{H}.npz") for f in range(C.FOLDS)] for k in CV_MODELS}
    y = np.concatenate([z["y"] for z in Z["proposed"]]).astype(float)
    pat = np.array([subj[int(c)] for z in Z["proposed"] for c in z["case"]])
    P = {k: np.concatenate([z["yp"].astype(float) for z in v]) for k, v in Z.items()}
    r = {}
    for k, p in P.items():
        r[k] = {**range_and_error(p, y), "RMSE": float(np.sqrt(np.mean((p - y) ** 2))),
                "RMSE_clipped": float(np.sqrt(np.mean((np.clip(p, 0, 100) - y) ** 2)))}
    clipped = {k: np.clip(p, 0, 100)[None] for k, p in P.items()}
    r["paired_all_clipped"] = {k: paired_difference(y, pat, clipped["proposed"], clipped[k])
                               for k in ("gru_bis", "anesnet", "xgb")}
    return r


def nested_anesnet():
    """Forecasts outside 0-100 of the AnesNet selected on the validation patients of every fold, by recording."""
    runs, cases, far_cases, near = {}, collections.Counter(), collections.Counter(), []
    for f in range(C.FOLDS):
        for H in C.HORIZONS:
            tags = [f"tune_nested{f}_anesnet_H{H}_{k}" for k in range(12)]
            if not all((C.RUNS / f"{t}.json").exists() for t in tags):
                return None
            val = [json.load(open(C.RUNS / f"{t}.json"))["val_MAE"] for t in tags]
            z = np.load(C.RUNS / f"{tags[int(np.argmin(val))]}.npz")
            p = z["yp"].astype(float)
            m, far = outside(p), (p < -50) | (p > 150)
            cases.update(z["case"][m].tolist())
            far_cases.update(z["case"][far].tolist())
            near += p[m & ~far].tolist()
            runs[f"f{f}_H{H}"] = {"outside": int(m.sum()), "beyond_150": int(far.sum()),
                                  "min": float(p.min()), "max": float(p.max())}
    return {"outside": sum(cases.values()), "cases_outside": len(cases), "beyond_150": sum(far_cases.values()),
            "cases_beyond_150": sorted(int(c) for c in far_cases),
            "range_of_the_others": [min(near), max(near)] if near else None,
            "max": max(r["max"] for r in runs.values()), "by_fold_and_horizon": runs}


def main():
    d, subj = load_arrays(), subjects()
    out = {"extreme": {}, "clip": {"fixed": {}, "cv": {}}, "nested_anesnet": nested_anesnet()}
    for H in C.HORIZONS:
        out["extreme"][str(H)] = extreme_summary(d, H)
        out["clip"]["fixed"][str(H)] = clip_fixed(H)
        out["clip"]["cv"][str(H)] = clip_cv(subj, H)
    dump("output_range.json", out)
    for H in C.HORIZONS:
        e, fixed, cv = out["extreme"][str(H)], out["clip"]["fixed"][str(H)], out["clip"]["cv"][str(H)]
        print(H, {k: v for k, v in e.items() if k != "examples"})
        print("   ", e["examples"][:3])
        print("   fixed", {k: (v["outside"], round(v["min"], 1), round(v["max"], 1),
                               round(v["MAE_clipped"] - v["MAE"], 5)) for k, v in fixed.items()})
        print("   cv", {k: (v["outside"], round(v["min"], 1), round(v["max"], 1), round(v["MAE"], 3),
                            round(v["MAE_clipped"], 3)) for k, v in cv.items() if k != "paired_all_clipped"})
        print("   ", {k: ci(v) for k, v in cv["paired_all_clipped"].items()})
    if out["nested_anesnet"]:
        print("nested AnesNet", {k: v for k, v in out["nested_anesnet"].items() if k != "by_fold_and_horizon"})


if __name__ == "__main__":
    main()
