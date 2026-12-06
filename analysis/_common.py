"""Helpers shared by the analysis scripts.

Importing this module puts the repository root and scripts/ on the import path. Results are written to results/
(or to the folder named by the environment variable DOA_RESULTS)."""
import collections
import csv
import gzip
import io
import json
import os
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402

from doa import config as C  # noqa: E402
from doa.metrics import public  # noqa: E402

RESULTS = Path(os.environ.get("DOA_RESULTS", C.ROOT / "results"))
RESULTS.mkdir(parents=True, exist_ok=True)
CASE_GROUPS = C.ROOT / "data" / "case_groups.csv"       # caseid, propofol, remifentanil, volatile
SQI_FILE = C.ARRAYS / "SQI.npy"                         # written by analysis/signal_quality.py
PHASES = ("induction", "maintenance", "emergence")
VITALDB_API = "https://api.vitaldb.net"


def load(tags):
    """First prediction file of the tags and the stacked forecasts (runs, windows) of all of them."""
    z = [np.load(C.RUNS / f"{t}.npz") for t in tags]
    assert all(np.array_equal(a["idx"], z[0]["idx"]) for a in z), tags
    return z[0], np.stack([a["yp"].astype(float) for a in z])


def case_spans(case):
    """First row and one past the last row of every recording in a per-second case array."""
    cut = np.r_[0, np.flatnonzero(np.diff(case)) + 1]
    return cut, np.r_[cut[1:], len(case)]


def drug_groups():
    """{caseid: (propofol pump data, remifentanil pump data)}, from analysis/cohort_flow.py."""
    with open(CASE_GROUPS, newline="") as f:
        return {int(r["caseid"]): (r["propofol"] == "1", r["remifentanil"] == "1") for r in csv.DictReader(f)}


def vitaldb_table(name):
    """Text of a VitalDB table ("cases" or "trks"); downloaded once and kept in the cache folder."""
    f = C.CACHE / f"vitaldb_{name}.csv"
    if not f.exists():
        with urllib.request.urlopen(f"{VITALDB_API}/{name}", timeout=300) as r:
            data = r.read()
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        f.write_bytes(data)
    return f.read_text(encoding="utf-8-sig")


def case_tracks():
    """{caseid: names of the tracks of the recording}."""
    tracks = collections.defaultdict(set)
    for r in csv.DictReader(io.StringIO(vitaldb_table("trks"))):
        tracks[int(r["caseid"])].add(r["tname"])
    return tracks


def ci(r, digits=3, flip=False):
    """'difference [lower, upper]' of a paired comparison, for the console."""
    a, (lo, hi) = r["diff"], r["ci"]
    if flip:
        a, lo, hi = -a, -hi, -lo
    return f"{a:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def dump(name, result):
    with open(RESULTS / name, "w") as f:
        json.dump(public(result), f, indent=1, default=float)
