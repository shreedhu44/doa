"""BIS signal-quality index (1 Hz) of every recording, aligned with the rows of the per-second arrays.

Downloads the BIS and SQI tracks of every case in the arrays of `scripts/build_dataset.py`, checks the BIS against
the stored one and writes the quality index to the arrays folder as SQI.npy (uint8, 255 = missing). Downloads are
kept per case in the cache folder, so an interrupted run resumes.

    python analysis/signal_quality.py [--workers 8]"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import vitaldb

from _common import SQI_FILE, case_spans
from doa import config as C

MISSING = 255


def download(caseid, bis, folder):
    """Save the quality index of a case and how well the downloaded BIS agrees with the stored rows `bis`."""
    f = folder / f"{caseid}.npz"
    if f.exists():
        return
    a = vitaldb.load_case(caseid, [C.TRACK_BIS, C.TRACK_SQI], 1)
    bis, T = np.asarray(bis, float), len(bis)
    if len(a) < T:
        a = np.r_[a, np.full((T - len(a), 2), np.nan)]
    x, s = a[:T, 0], a[:T, 1]
    ok = ~np.isnan(x) & ~np.isnan(bis)
    largest = float(np.max(np.abs(x[ok] - bis[ok]))) if ok.any() else -1.0
    mismatch = int(np.sum(np.isnan(x) != np.isnan(bis)))
    sqi = np.where(np.isnan(s), MISSING, np.clip(np.round(s), 0, 100)).astype(np.uint8)
    np.savez(f, sqi=sqi, bis_diff=largest, nan_mismatch=mismatch, rows=len(a))


def main(workers):
    folder = C.CACHE / "sqi"
    folder.mkdir(parents=True, exist_ok=True)
    case = np.asarray(np.load(C.ARRAYS / "CASE.npy", mmap_mode="r"))
    bis = np.load(C.ARRAYS / "BIS.npy", mmap_mode="r")
    cut, end = case_spans(case)
    ids = [int(c) for c in case[cut]]
    with ThreadPoolExecutor(workers) as ex:
        jobs = [ex.submit(download, c, bis[a:b], folder) for c, a, b in zip(ids, cut, end)]
        for n, job in enumerate(as_completed(jobs), 1):
            try:
                job.result()
            except Exception as err:
                print("ERR", err, flush=True)
            if n % 250 == 0:
                print(n, len(ids), flush=True)
    out, bad = np.full(len(case), MISSING, np.uint8), []
    for c, a, b in zip(ids, cut, end):
        f = folder / f"{c}.npz"
        if not f.exists():
            bad.append((c, "missing"))
            continue
        z = np.load(f)
        out[a:b] = z["sqi"]
        if z["bis_diff"] > 1e-3 or z["nan_mismatch"] > 0:
            bad.append((c, float(z["bis_diff"]), int(z["nan_mismatch"])))
    np.save(SQI_FILE, out)
    print("DONE", len(ids), "cases; not matching the stored BIS:", len(bad), bad[:20])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    main(ap.parse_args().workers)
