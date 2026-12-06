"""Prediction intervals calibrated on patients that took no part in training or model selection.

The test patients are divided into two halves; the conformal offset applied to one half is calibrated on the other
(cross-fitting), giving every calibration window the same weight ("window") or every calibration patient the same
weight ("patient"). Coverage, width and interval score are reported per window and per patient with a
patient-clustered bootstrap. Needs `scripts/predict_streams.py` and the main stage of `scripts/train_xgboost.py`.
Writes results/intervals.json and runs/interval_offsets_H*.npz (halves and offsets of the patient-weighted scheme,
read by `analysis/natural_gaps.py` and `analysis/frozen_inference.py --stage gaps`).

    python analysis/intervals.py"""
import numpy as np

from _common import PHASES, dump
from doa import config as C
from doa.data import load_arrays, phase_labels, subjects
from doa.metrics import patient_weights

BOOT = 2000
LEVEL = 0.95
OTHERS = ("quantile XGBoost", "dropout x factor", "constant width")


def weighted_quantile(s, w, level):
    order = np.argsort(s)
    c = np.cumsum(w[order]) / w.sum()
    return float(s[order][min(np.searchsorted(c, level), len(s) - 1)])


def interval_score(y, lo, hi):
    """Width plus 40 times the distance of a missed target from the interval, per window (mean over the models)."""
    lo, hi = np.clip(lo, 0, 100), np.clip(hi, 0, 100)
    return ((hi - lo) + 40 * np.maximum(lo - y, 0) + 40 * np.maximum(y - hi, 0)).mean(0)


def summarize(y, lo, hi, inv, n_patients, masks, wb):
    """Coverage, width and score in every stratum, weighting windows or patients equally."""
    score = interval_score(y, lo, hi)
    lo, hi = np.clip(lo, 0, 100), np.clip(hi, 0, 100)
    hit, width = ((y >= lo) & (y <= hi)).mean(0), (hi - lo).mean(0)
    r = {}
    for name, m in masks.items():
        n = np.bincount(inv[m], minlength=n_patients).astype(float)
        has = n > 0

        def both(v):
            s = np.bincount(inv[m], v[m], n_patients)
            per_patient = s[has] / n[has]
            boot_window = (wb @ s) / np.maximum(wb @ n, 1)
            boot_patient = (wb[:, has] @ per_patient) / np.maximum(wb[:, has].sum(1), 1)
            return {"window": float(s.sum() / n.sum()),
                    "window_ci": np.percentile(boot_window, [2.5, 97.5]).tolist(),
                    "patient": float(per_patient.mean()),
                    "patient_ci": np.percentile(boot_patient, [2.5, 97.5]).tolist()}

        r[name] = {"windows": int(m.sum()), "patients": int(has.sum()),
                   "coverage": both(hit), "width": both(width), "score": both(score)}
        if name == "all":
            coverage = np.bincount(inv[m], hit[m], n_patients)[has] / n[has]
            r[name]["patients_below_90"] = float(np.mean(coverage < 0.9))
            r[name]["patient_coverage_p10_p50"] = np.percentile(coverage, [10, 50]).tolist()
    return r


def cross_fit(methods, side, inv, w_patient, scheme):
    """Intervals and offsets of every method; the offset used on one half of the patients comes from the other.

    A method is (nonconformity score, lower bound, upper bound, scale of the offset or None), one row per model."""
    intervals, offsets = {}, {}
    for name, (score, lower, upper, scale) in methods.items():
        lo, hi, offsets[name] = np.zeros(lower.shape), np.zeros(upper.shape), []
        for a in (0, 1):
            cal, ev = side == a, side != a
            w = w_patient[cal] if scheme == "patient" else np.ones(cal.sum())
            n_eff = len(np.unique(inv[cal])) if scheme == "patient" else int(cal.sum())
            level = min(1.0, np.ceil(LEVEL * (n_eff + 1)) / n_eff)
            for s in range(len(lower)):
                q = weighted_quantile(score[s, cal], w, level)
                margin = q if scale is None else q * scale[s, ev]
                lo[s, ev] = lower[s, ev] - margin
                hi[s, ev] = upper[s, ev] + margin
                offsets[name].append(q)
        intervals[name] = (lo, hi)
    return intervals, offsets


def horizon(d, subj, H):
    z = np.load(C.RUNS / f"interval_proposed_H{H}.npz")
    x = np.load(C.RUNS / f"xgb_quantile_H{H}.npz")
    mc = np.load(C.RUNS / f"interval_mcdropout_H{H}.npz")
    y, case, start = z["y"].astype(float), z["case"], z["start"]
    patients, inv = np.unique(np.array([subj[int(c)] for c in case]), return_inverse=True)
    n_patients = len(patients)
    half = np.random.RandomState(0).permutation(n_patients) % 2
    side = half[inv]
    windows = np.bincount(inv).astype(float)
    point, Q = z["test"].astype(float), z["qtest"].astype(float)
    qlo, qhi = Q.min(-1), Q.max(-1)
    xlo, xhi = x["test"].min(1), x["test"].max(1)
    mc_mean, mc_sd = mc["test"].astype(float), mc["sd"].astype(float) + 1e-3
    methods = {
        "proposed": (np.maximum(qlo - y, y - qhi), qlo, qhi, None),
        "constant width": (np.abs(y - point), point, point, None),
        "dropout x factor": (np.abs(y - mc_mean) / mc_sd, mc_mean, mc_mean, mc_sd),
        "quantile XGBoost": (np.maximum(xlo - y, y - xhi)[None], xlo[None], xhi[None], None),
    }
    phase = phase_labels(d, case, start, H)
    masks = {"all": np.ones(len(y), bool), **{p: phase == p for p in PHASES}}
    wb = patient_weights(n_patients, BOOT)
    res = {}
    for scheme in ("window", "patient"):
        intervals, offsets = cross_fit(methods, side, inv, 1.0 / windows[inv], scheme)
        res[scheme] = {}
        for k, (lo, hi) in intervals.items():
            q = offsets[k]
            res[scheme][k] = {**summarize(y, lo, hi, inv, n_patients, masks, wb),
                              "offsets": [float(np.mean(q)), float(np.min(q)), float(np.max(q))]}
        if scheme == "patient":
            np.savez(C.RUNS / f"interval_offsets_H{H}.npz", half=half, patients=patients,
                     offs=np.array(offsets["proposed"]).reshape(2, -1))
        # paired difference of the interval score to the other methods (patient bootstrap)
        for other in OTHERS:
            diff = np.bincount(inv, interval_score(y, *intervals["proposed"]) - interval_score(y, *intervals[other]),
                               n_patients)
            boot = (wb @ diff) / (wb @ windows)
            res[scheme][f"score proposed - {other}"] = [float(diff.sum() / windows.sum())] + \
                np.percentile(boot, [2.5, 97.5]).tolist()
    res["uncalibrated"] = {
        "raw quantiles": summarize(y, qlo, qhi, inv, n_patients, masks, wb),
        "dropout +/- 2 SD": summarize(y, mc_mean - 2 * mc_sd, mc_mean + 2 * mc_sd, inv, n_patients, masks, wb)}
    return res, n_patients


def report(H, res, n_patients):
    def cov(t):
        return f"{100 * t['coverage']['window']:.1f}/{100 * t['coverage']['patient']:.1f}"

    print(f"H = {H} s, {n_patients} patients")
    for scheme in ("window", "patient"):
        for k in ("proposed", "constant width", "quantile XGBoost", "dropout x factor"):
            v = res[scheme][k]
            a = v["all"]
            lo, hi = a["coverage"]["patient_ci"]
            print(f"  {scheme:<8}{k:<18} cov w/p {cov(a)} [{100 * lo:.1f},{100 * hi:.1f}] "
                  f"width {a['width']['window']:.1f}/{a['width']['patient']:.1f} "
                  f"score {a['score']['window']:.1f}/{a['score']['patient']:.1f} "
                  f"<90%: {100 * a['patients_below_90']:.0f}% "
                  f"| ind {cov(v['induction'])} maint {cov(v['maintenance'])} emerg {cov(v['emergence'])} "
                  f"off {v['offsets'][0]:.2f}")
        print("    ", {k: [round(t, 2) for t in v] for k, v in res[scheme].items() if k.startswith("score ")})
    for k, v in res["uncalibrated"].items():
        a = v["all"]
        print(f"  uncal   {k:<18} cov w/p {cov(a)} width {a['width']['window']:.1f}")


def main():
    d, subj, out = load_arrays(), subjects(), {}
    for H in C.HORIZONS:
        out[str(H)], n_patients = horizon(d, subj, H)
        report(H, out[str(H)], n_patients)
    dump("intervals.json", out)


if __name__ == "__main__":
    main()
