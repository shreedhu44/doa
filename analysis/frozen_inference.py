"""Evaluations that run the trained models again; nothing is retrained (GPU recommended).

    python analysis/frozen_inference.py --stage own | gaps | anesnet

own      30-s and 120-s forecasts on test windows selected on the quality of their own target (valid BIS and
         signal quality of at least 50 at the target), not on that of the 60-s target.
         Needs `analysis/target_quality.py`.
gaps     simulated sensor gaps at 60 s with the intervals calibrated on independent patients.
         Needs `analysis/intervals.py`.
anesnet  cross-validated adapted AnesNet with the numeric inputs clipped to the range of the training cases.
         Needs the cv stage of `scripts/train_networks.py`.

All stages need the main stage of `scripts/train_networks.py` and `scripts/train_xgboost.py`. Each stage writes
results/frozen_<stage>.json; the first also keeps its forecasts in runs/frozen_own_H*.npz."""
import argparse

import numpy as np
import torch
import xgboost as xgb

from _common import PHASES, ci, dump
from doa import config as C
from doa.data import (channel_stats, load_arrays, make_split, phase_labels, samples, subjects, summary_features,
                      window_features)
from doa.metrics import mean_scores, paired_difference
from doa.training import DEV, WindowStore, fixed_gap, load_network, predict

STREAMS = {"BIS": ("bis",), "EEG": ("eeg",), "BIS+EEG": ("bis", "eeg"), "drugs": ("drug",)}
GAPS = (10, 30, 60, 120, 300)


def on_device(x):
    return torch.from_numpy(np.asarray(x)).to(DEV)


def boosted_models(H):
    models = []
    for s in C.SEEDS:
        m = xgb.XGBRegressor()
        m.load_model(C.RUNS / f"xgb_H{H}_s{s}.ubj")
        models.append(m)
    return models


def own_stage(d, subj):
    _, cases = make_split(d)
    store = WindowStore(d, channel_stats(d, cases, "fixed"))
    out = {}
    for H in (30, 120):
        start = np.load(C.RUNS / f"own_starts_test_H{H}.npy")
        start = np.sort(np.random.RandomState(3).choice(start, 60_000, replace=False))
        y = d["BIS"][start + C.W + H].astype(float)
        case = d["CASE"][start].astype(int)
        pat = np.array([subj[c] for c in case])
        P = {}
        for k in ("proposed", "gru_bis"):
            runs = []
            for s in C.SEEDS:
                net, ck = load_network(f"{k}_H{H}_s{s}")
                runs.append(predict(net, store, on_device(start), ck["scale"])[0])
            P[k] = np.stack(runs)
        F = window_features(d, start)
        P["xgb"] = np.stack([m.predict(F) for m in boosted_models(H)]).astype(float)
        P["persistence"] = np.asarray(d["NUM"][start + C.W - 1, 0], float)[None]
        phase = phase_labels(d, case, start, H)
        r = {"windows": len(y), "patients": int(len(np.unique(pat))),
             "share_also_in_60s_index": float(np.isin(start, d["win_start"]).mean()),
             "phase": {ph: int((phase == ph).sum()) for ph in PHASES + ("unclassified",)},
             "metrics": {k: mean_scores(y, p) for k, p in P.items()},
             "paired": {k: paired_difference(y, pat, P["proposed"], P[k]) for k in ("gru_bis", "xgb", "persistence")},
             "phase_paired": {ph: {k: paired_difference(y, pat, P["proposed"], P[k], mask=phase == ph)
                                   for k in ("gru_bis", "xgb")} for ph in PHASES},
             "RMSE": {k: float(np.sqrt(((p - y) ** 2).mean())) for k, p in P.items()}}
        out[str(H)] = r
        np.savez(C.RUNS / f"frozen_own_H{H}.npz", start=start, y=y, **{k: v.astype(np.float32) for k, v in P.items()})
        print(H, {k: round(v["MAE"]["mean"], 3) for k, v in r["metrics"].items()},
              {k: ci(v) for k, v in r["paired"].items()}, r["RMSE"], r["phase"], flush=True)
    dump("frozen_own.json", out)


def gaps_stage(d, subj):
    H = 60
    split, cases = make_split(d)
    store = WindowStore(d, channel_stats(d, cases, "fixed"))
    _, start, y = samples(d, split, H)["test"]
    y = y.astype(float)
    pat = np.array([subj[c] for c in d["CASE"][start].astype(int)])
    o = np.load(C.RUNS / f"interval_offsets_H{H}.npz")
    half = dict(zip(o["patients"].tolist(), o["half"].tolist()))
    side = np.array([half[p] for p in pat])
    offsets = o["offs"]                           # offsets[a][seed] is applied to the patients of the other half
    inv = np.unique(pat, return_inverse=True)[1]
    n = np.bincount(inv).astype(float)
    start = on_device(start)
    nets = {k: [load_network(f"{k}_H{H}_s{s}") for s in C.SEEDS] for k in ("proposed", "gru_nogaps")}
    trees = boosted_models(H)
    rows = []
    for name, groups, gap in [("none", (), 0)] + [(k, g, t) for k, g in STREAMS.items() for t in GAPS]:
        F, last = [], []
        for b in torch.split(start, 4000):
            e, num = store.batch(b, fixed_gap(len(b), groups, gap))
            num = (num * store.s["nsd"] + store.s["nmu"]).cpu().numpy()
            e = (e * store.s["esd"] + store.s["emu"]).cpu().numpy()
            F.append(summary_features(num, e))
            last.append(num[:, -1, 0])
        F = np.concatenate(F)
        row = {"lost": name, "gap": gap, "persistence": float(np.abs(np.concatenate(last) - y).mean()),
               "xgb": float(np.mean([np.abs(m.predict(F) - y).mean() for m in trees]))}
        for k, group in nets.items():
            mae, cover_window, cover_patient, width = [], [], [], []
            for s, (net, ck) in enumerate(group):
                p, q = predict(net, store, start, ck["scale"], groups, gap, batch=2048)
                offset = offsets[1 - side, s]
                lo, hi = np.clip(q.min(1) - offset, 0, 100), np.clip(q.max(1) + offset, 0, 100)
                hit = (y >= lo) & (y <= hi)
                mae.append(np.abs(p - y).mean())
                cover_window.append(hit.mean())
                cover_patient.append((np.bincount(inv, hit) / n).mean())
                width.append((hi - lo).mean())
            row[k] = {"MAE": float(np.mean(mae))}
            if k == "proposed":                   # the offsets were calibrated for this model
                row[k].update(coverage_window=float(np.mean(cover_window)),
                              coverage_patient=float(np.mean(cover_patient)), width=float(np.mean(width)))
        rows.append(row)
        print(row, flush=True)
    dump("frozen_gaps.json", rows)


def anesnet_stage(d, subj):
    out, store, raw = {}, None, None
    for f in range(C.FOLDS):
        _, cases = make_split(d, f)
        stats = channel_stats(d, cases, f"fold{f}")
        limits = channel_stats(d, cases, f"fold{f}", clip=True)
        if store is None:
            store = WindowStore(d, stats)
            raw = store.num
        store.num = raw
        store.set_stats(stats)                    # the standardization stays that of the trained model
        lo, hi = on_device(limits["lo"]), on_device(limits["hi"])
        for H in C.HORIZONS:
            net, ck = load_network(f"cv_anesnet_f{f}_H{H}")
            z = np.load(C.RUNS / f"cv_anesnet_f{f}_H{H}.npz")
            start = on_device(d["win_start"][z["idx"]])
            y = z["y"].astype(float)
            store.num = raw
            p0 = predict(net, store, start, ck["scale"])[0]
            store.num = torch.minimum(torch.maximum(raw, lo), hi)
            p1 = predict(net, store, start, ck["scale"])[0]
            store.num = raw
            out[f"f{f}_H{H}"] = {
                "check_max_diff_to_saved": float(np.abs(p0 - z["yp"]).max()),
                "outside_before": int(((p0 < 0) | (p0 > 100)).sum()),
                "outside_after": int(((p1 < 0) | (p1 > 100)).sum()),
                "min_max_after": [float(p1.min()), float(p1.max())],
                "MAE_before": float(np.abs(p0 - y).mean()),
                "MAE_before_clipped_output": float(np.abs(np.clip(p0, 0, 100) - y).mean()),
                "MAE_after": float(np.abs(p1 - y).mean())}
            print(f, H, out[f"f{f}_H{H}"], flush=True)
    dump("frozen_anesnet.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["own", "gaps", "anesnet"], required=True)
    stage = {"own": own_stage, "gaps": gaps_stage, "anesnet": anesnet_stage}[ap.parse_args().stage]
    stage(load_arrays(), subjects())
