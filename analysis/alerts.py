"""Alerts at their operating points, with patient-level uncertainty.

For every method, horizon and target rate of false alarms (threshold set on the validation recordings as in
`scripts/evaluate_alerts.py`): realized false alarms on the validation and test recordings, sensitivity, precision,
lead time, differences to the proposed model with a patient bootstrap, lead on the episodes that both methods
detect, and the episodes and alarms that follow degraded input (BIS input unchanged for the last 30 s, or signal
quality below 50 in at least 30 of the last 60 s). Needs `scripts/predict_streams.py` and
`analysis/signal_quality.py`. Writes results/alerts.json.

    python analysis/alerts.py"""
import numpy as np

from _common import SQI_FILE, dump          # also puts scripts/ on the import path
import evaluate_alerts as A
from doa import config as C
from doa.data import load_arrays, subjects
from doa.metrics import patient_weights

RATES = (1, 2, 4, 8)       # target false alarms per at-risk hour
TINY = 1e-9


def degraded_input(d, sqi, R):
    """Grid positions of the recordings R at which the input of the last minute is degraded."""
    bis_input = np.asarray(d["NUM"][:, 0])
    rows = np.minimum(R["row"][:, None] - np.arange(0, 60)[None], len(bis_input) - 1).clip(0)
    same = d["CASE"][rows] == R["case"][:, None]
    b = bis_input[rows[:, :30]]
    frozen = (b == b[:, :1]).all(1) & same[:, :30].all(1)
    q = sqi[rows]
    low_quality = (((q < C.SQI_MIN) | (q > 100)) & same).sum(1) >= 30
    return frozen | low_quality


def ratio_ci(w, num, den):
    """Ratio of two per-patient sums with a 95% CI from the patient bootstrap weights w."""
    boot = (w @ num) / np.maximum(w @ den, TINY)
    return [float(num.sum() / max(den.sum(), TINY))] + np.percentile(boot, [2.5, 97.5]).tolist()


def difference_ci(w, n1, d1, n2, d2):
    boot = (w @ n1) / np.maximum(w @ d1, TINY) - (w @ n2) / np.maximum(w @ d2, TINY)
    diff = float(n1.sum() / max(d1.sum(), TINY) - n2.sum() / max(d2.sum(), TINY))
    return [diff] + np.percentile(boot, [2.5, 97.5]).tolist()


def joint_lead(runs_a, runs_b):
    """Lead times on the episodes detected by both methods, averaged over the paired runs."""
    runs_b = runs_b * (len(runs_a) // len(runs_b))          # a method without seeds is compared with every seed
    diff, lead_a, lead_b = [], [], []
    for ra, rb in zip(runs_a, runs_b):
        both = (ra["_found"] > 0) & (rb["_found"] > 0)
        diff.append(np.nanmedian((ra["_lead"] - rb["_lead"])[both]))
        lead_a.append(np.nanmedian(ra["_lead"][both]))
        lead_b.append(np.nanmedian(rb["_lead"][both]))
    return {"lead_diff_joint_median": float(np.mean(diff)),
            "lead_joint": [float(np.mean(lead_a)), float(np.mean(lead_b))]}


def event_results(V, E, event, pidx, w, degraded):
    n_patients = w.shape[1]

    def by_patient(idx, v=None):
        return np.bincount(pidx[idx], v, n_patients).astype(float) if len(idx) else np.zeros(n_patients)

    TV, TE = A.excursions(V, event, True, 3), A.excursions(E, event, True, 3)
    onset = TE["onset"]
    hours = by_patient(np.flatnonzero(TE["at_risk"])) * C.STRIDE / 3600
    episodes = by_patient(onset)
    after_degraded = np.array([degraded[max(o - 6, 0):o].any() for o in onset], bool)
    total_hours = float(hours.sum())
    hours_degraded = float((TE["at_risk"] & degraded).sum() * C.STRIDE / 3600)
    res = {"test": {"new_episodes": len(onset), "all_episodes": TE["all"], "at_risk_hours": total_hours,
                    "patients_with_new": int(len(np.unique(pidx[onset]))),
                    "episodes_after_degraded_input": int(after_degraded.sum()),
                    "at_risk_hours_degraded": hours_degraded},
           "validation": {"new_episodes": len(TV["onset"]),
                          "at_risk_hours": float(TV["at_risk"].sum() * C.STRIDE / 3600)}}

    def operating_point(sv, se, rate):
        """Results of one method (rows of sv and se: seeds) and its per-patient sums for the comparisons."""
        thr = [A.threshold(V, TV, v, event, rate) for v in sv]
        runs = [A.evaluate(E, TE, e, t, event) for e, t in zip(se, thr)]
        val = [A.evaluate(V, TV, v, t, event) for v, t in zip(sv, thr)]
        detected = np.mean([by_patient(onset, r["_found"]) for r in runs], 0)
        alarms = np.mean([by_patient(r["_alarm"]) for r in runs], 0)
        true = np.mean([by_patient(r["_alarm"], r["_true"].astype(float)) for r in runs], 0)
        false = alarms - true
        early = np.mean([by_patient(onset, (np.nan_to_num(r["_lead"]) >= 60).astype(float)) for r in runs], 0)
        sens_degraded = np.nan
        if after_degraded.any():
            sens_degraded = np.mean([np.mean(r["_found"][after_degraded]) for r in runs])
        sens_clean = np.mean([np.mean(r["_found"][~after_degraded]) for r in runs])
        false_degraded = np.mean([np.sum(~r["_true"] & degraded[r["_alarm"]]) for r in runs])
        false_clean = np.mean([np.sum(~r["_true"] & ~degraded[r["_alarm"]]) for r in runs])
        block = {"threshold": float(np.mean(thr)),
                 "validation_fa_h": float(np.mean([v["false_alarms_per_hour"] for v in val])),
                 "sensitivity": ratio_ci(w, detected, episodes), "precision": ratio_ci(w, true, alarms),
                 "fa_h": ratio_ci(w, false, hours), "alarms_h": float(alarms.sum() / hours.sum()),
                 "median_lead": float(np.mean([r["median_lead"] for r in runs])),
                 "lead_iqr": np.nanpercentile(np.concatenate([r["_lead"] for r in runs]), [25, 75]).tolist(),
                 "sens_lead_ge_60": ratio_ci(w, early, episodes),
                 "sens_after_degraded_input": float(sens_degraded), "sens_clean_input": float(sens_clean),
                 "fa_h_degraded": float(false_degraded / max(hours_degraded, TINY)),
                 "fa_h_clean": float(false_clean / max(total_hours - hours_degraded, TINY)),
                 "missed": float(episodes.sum() - detected.sum())}
        return block, {"detected": detected, "true": true, "alarms": alarms, "false": false, "runs": runs}

    for H in C.HORIZONS:
        grid = {name: (A.scores_on_grid(V, name, H), A.scores_on_grid(E, name, H)) for name in A.METHODS}
        for rate in RATES:
            block, sums = {}, {}
            for name, (sv, se) in grid.items():
                block[name], sums[name] = operating_point(sv, se, rate)
            a = sums["proposed"]
            for name in A.METHODS[:-1]:
                b = sums[name]
                block["proposed"][f"vs_{name}"] = {
                    "sensitivity": difference_ci(w, a["detected"], episodes, b["detected"], episodes),
                    "precision": difference_ci(w, a["true"], a["alarms"], b["true"], b["alarms"]),
                    "fa_h": difference_ci(w, a["false"], hours, b["false"], hours),
                    **joint_lead(a["runs"], b["runs"])}
            res[f"{H} s, {rate}/h"] = block
            print(event, H, rate, {k: (round(v["threshold"], 1), [round(x, 3) for x in v["sensitivity"]],
                                       round(v["precision"][0], 3), round(v["fa_h"][0], 2), v["median_lead"])
                                   for k, v in block.items()}, flush=True)
            print("     vs", {k: {m: ([round(x, 3) for x in v] if isinstance(v, list) else round(v, 1))
                                  for m, v in c.items()}
                              for k, c in block["proposed"].items() if k.startswith("vs_")}, flush=True)
    return res


def main():
    d, subj = load_arrays(), subjects()
    sqi = np.asarray(np.load(SQI_FILE, mmap_mode="r"))
    V, E = A.recordings(d, subj, 0), A.recordings(d, subj, 1)
    patients = np.unique(E["patient"])
    w = patient_weights(len(patients), 2000)
    pidx = np.searchsorted(patients, E["patient"])
    degraded = degraded_input(d, sqi, E)
    out = {"degraded_share_of_grid": float(degraded.mean())}
    for event in ("light", "deep"):
        out[event] = event_results(V, E, event, pidx, w, degraded)
    dump("alerts.json", out)


if __name__ == "__main__":
    main()
