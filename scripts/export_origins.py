"""Sampled forecast origins of every experiment (data/origins/*.npz).

An origin is a 300-s input window, identified by its case and by the second of the recording at which the window starts;
the forecast is issued at the end of the window. All models of a comparison are trained and scored on the same origins.
One file is written for the fixed partition (`fixed.npz`) and one for every cross-validation fold (`fold0.npz` ...).
Each holds, for the roles below, the arrays `<role>_case`, `<role>_second` and `<role>_keep_H30|60|120`:

    train, val        60,000 and 25,000 windows for the networks
    xgb_train, xgb_val  150,000 and 37,500 windows for gradient boosting
    test              60,000 windows scored for every model
    calibration       25,000 validation windows used for the validation-calibrated intervals

Windows are drawn at random without replacement from all windows of the partition whose 60-s target passes the range and
signal-quality rules (`doa.features.valid_windows`). `keep_H<h>` marks the windows used at horizon h: a window is
dropped at a horizon if its target lies beyond the end of the recording or is not a BIS value between 0 and 100.

    python scripts/export_origins.py            # write the files (needs scripts/build_dataset.py)
    python scripts/export_origins.py --check    # compare the regenerated origins with the stored files"""
import argparse

import _path  # noqa: F401
import numpy as np

from doa import config as C
from doa.data import load_arrays, make_split, subsample, targets

OUT = C.ROOT / "data" / "origins"
ROLES = (("train", "train", 60_000, 1), ("val", "val", 25_000, 2), ("xgb_train", "train", 150_000, 1),
         ("xgb_val", "val", 37_500, 2), ("test", "test", 60_000, 3), ("calibration", "val", 25_000, 12))


def origins(d, first_row, fold):
    """Arrays of one partition; the draws are those of `doa.data.samples` and `doa.data.calibration_sample`."""
    split, _ = make_split(d, fold)
    out = {}
    for role, part, size, seed in ROLES:
        idx = subsample(split[part], size, seed)
        case = d["win_case"][idx]
        out[f"{role}_case"] = case.astype(np.int32)
        out[f"{role}_second"] = (d["win_start"][idx] - first_row[case]).astype(np.int32)
        for H in C.HORIZONS:
            out[f"{role}_keep_H{H}"] = np.isin(idx, targets(d, idx, H)[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    check = ap.parse_args().check
    d = load_arrays()
    cut = np.r_[0, np.flatnonzero(np.diff(d["CASE"])) + 1]
    first_row = np.zeros(int(d["CASE"].max()) + 1, np.int64)
    first_row[d["CASE"][cut]] = cut
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fold in [("fixed", None)] + [(f"fold{f}", f) for f in range(C.FOLDS)]:
        o = origins(d, first_row, fold)
        if check:
            stored = np.load(OUT / f"{name}.npz")
            assert sorted(stored.files) == sorted(o) and all(np.array_equal(stored[k], v) for k, v in o.items()), name
            print(f"{name}: agrees with the stored origins")
        else:
            np.savez_compressed(OUT / f"{name}.npz", **o)
            print(f"{name}: " + ", ".join(f"{role} {len(o[role + '_case']):,}" for role, *_ in ROLES))


if __name__ == "__main__":
    main()
