"""Offline versus streaming inputs at all horizons.

For every tested origin the inputs are rebuilt from a copy of the raw recording without any record of the origin second
or later, and inputs, forecasts and quantiles are compared with those built from the whole recording. Origins are chosen
to cover the regular 10-s grid, the first complete window, 20 consecutive seconds (bin boundaries) and BIS dropouts of at
least 60 s (inside, at the end and 30 s after). --negative-control adds a non-causal filter, which the test must detect.

    python scripts/replay_test.py [--cases 10] [--case-ids 12 34 ...] [--negative-control]"""
import argparse
import copy
import json
import sys

import _path  # noqa: F401
import numpy as np
import torch
import vitaldb
from scipy.signal import butter, filtfilt

from doa import config as C
from doa.data import channel_stats, cohort, load_arrays, make_split
from doa.features import assemble_channels, valid_windows
from doa.training import DEV, load_network

TRACKS = list(dict.fromkeys([C.TRACK_BIS, C.TRACK_SQI, C.TRACK_EEG] + [t for tracks, _ in C.NUMERIC for t in tracks]))
USED = [c for g in ("bis", "drug") for c in C.GROUPS[g]]           # numeric channels read by the proposed model


def open_recording(caseid):
    api = sys.modules[vitaldb.load_case.__module__]
    return vitaldb.VitalFile(f"{api.api_url}/{api.DATASET_VERSION}/{caseid}.vital", TRACKS)


def channels(recording, noncausal=False):
    c = assemble_channels(recording.to_numpy)
    if noncausal:
        b, a = butter(2, 0.05)
        for k in ("num", "eeg"):
            c[k] = filtfilt(b, a, c[k], axis=0).astype(np.float32) if len(c[k]) > 30 else c[k]
    return c


def withhold_after(recording, end):
    """Copy of the recording without any record of second `end` or later; waveforms are cut sample by sample."""
    r = copy.deepcopy(recording)
    for track in r.trks.values():
        kept = []
        for rec in track.recs:
            if track.type == 1:
                n = int(round(end * track.srate)) - int(np.ceil((rec["dt"] - r.dtstart) * track.srate))
                if n <= 0:
                    continue
                rec["val"] = rec["val"][:n]
                kept.append(rec)
            elif max(0, int(rec["dt"] - r.dtstart)) < end:
                kept.append(rec)
        track.recs = kept
    return r


def dropouts(bis, min_len=60):
    """(first, last + 1) rows of runs without a valid BIS that last at least min_len seconds."""
    bad = np.r_[False, np.isnan(bis) | (bis < C.BIS_RANGE[0]) | (bis > C.BIS_RANGE[1]), False]
    edge = np.flatnonzero(np.diff(bad.astype(int)))
    return [(a, b) for a, b in zip(edge[::2], edge[1::2]) if b - a >= min_len]


def origins(full, rng):
    """Window ends e (the window holds rows e - W .. e - 1) with the reason for testing them."""
    T, out = len(full["bis"]), {}
    starts = valid_windows(full["bis"], full["sqi"])[0]
    if len(starts):
        for a in starts[np.unique(np.linspace(0, len(starts) - 1, 6).round().astype(int))]:
            out[int(a) + C.W] = "grid"
        a = int(rng.choice(starts)) + C.W
        for e in range(a, min(a + 20, T)):
            out.setdefault(e, "consecutive seconds")
    out.setdefault(C.W, "first window")
    for a, b in dropouts(full["bis"])[:4]:
        for e in (a + 30, b, b + 30):
            if C.W <= e <= T:
                out[int(e)] = "dropout"
    return dict(sorted(out.items()))


def main(case_ids, noncausal):
    d = load_arrays()
    s = channel_stats(d, make_split(d)[1], "fixed")
    nets = {H: load_network(f"proposed_H{H}_s0") for H in C.HORIZONS}
    x = lambda v, m, sd: torch.from_numpy(((v - m) / sd)[None].astype(np.float32)).to(DEV)

    def forecasts(c, a, b):
        out = []
        for net, ck in nets.values():
            with torch.no_grad():
                y, _, q = net(x(c["eeg"][a:b], s["emu"], s["esd"]), x(c["num"][a:b], s["nmu"], s["nsd"]))
            out.append(torch.cat([y, q.ravel()]).cpu().numpy() * ck["scale"][1] + ck["scale"][0])
        return np.concatenate(out)

    rng, rows = np.random.default_rng(0), []
    for c in case_ids:
        rec = open_recording(c)
        full = channels(rec, noncausal)
        both = [name for tracks, name in C.NUMERIC if len(tracks) > 1 and all(t in rec.trks for t in tracks)]
        second = [name for tracks, name in C.NUMERIC if len(tracks) > 1 and tracks[0] not in rec.trks and tracks[1] in rec.trks]
        for e, why in origins(full, rng).items():
            part = channels(withhold_after(rec, e), noncausal)
            a = e - C.W
            diff = np.abs(full["num"][a:e] - part["num"][a:e]).max(0)
            rows.append({"case": int(c), "origin": int(e), "kind": why, "both_tracks": both, "second_track": second,
                         "input_used": float(max(diff[USED].max(), np.abs(full["eeg"][a:e] - part["eeg"][a:e]).max())),
                         "input_other": float(np.delete(diff, USED).max()),
                         "forecast": float(np.abs(forecasts(full, a, e) - forecasts(part, a, e)).max())})
        mine = [r for r in rows if r["case"] == c]
        print(f"case {c}: {len(mine)} origins, largest difference in inputs {max(r['input_used'] for r in mine):.3g}, "
              f"in unused channels {max(r['input_other'] for r in mine):.3g}, in forecasts {max(r['forecast'] for r in mine):.3g}", flush=True)
    name = "results_replay_negative_control.json" if noncausal else "results_replay.json"
    (C.RUNS / name).write_text(json.dumps(rows, indent=1))
    for kind in sorted({r["kind"] for r in rows}):
        k = [r for r in rows if r["kind"] == kind]
        print(f"{kind}: {len(k)} origins in {len({r['case'] for r in k})} cases, largest input difference "
              f"{max(r['input_used'] for r in k):.3g}, largest forecast difference {max(r['forecast'] for r in k):.3g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=10)
    ap.add_argument("--case-ids", type=int, nargs="*")
    ap.add_argument("--negative-control", action="store_true")
    a = ap.parse_args()
    test = sorted(c for c, (_, p) in cohort().items() if p == "test")
    ids = a.case_ids or sorted(np.random.default_rng(1).choice(test, a.cases, replace=False).tolist())
    main(ids, a.negative_control)
