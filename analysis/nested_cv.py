"""Nested patient-grouped cross-validation.

Every choice (hyperparameters, checkpoint, gap augmentation, input set) is made on the validation patients of a
fold, so the test patients of a fold take part in no choice made for that fold. The script reads the selection of
every finished fold, pools the test forecasts of the selected models and compares them with the baselines tuned in
the same way. Needs the nested and cv stages of `scripts/train_networks.py` and `scripts/train_xgboost.py` and
`analysis/cohort_flow.py` (data/case_groups.csv); folds that are not finished are left out. Writes
results/nested_cv.json.

    python analysis/nested_cv.py"""
import json

import numpy as np

from _common import PHASES, ci, drug_groups, dump
from doa import config as C
from doa.data import load_arrays, phase_labels, subjects
from doa.metrics import growth, paired_difference, patient_weights, scores

COMPARED = ("nested_xgb", "nested_xgb_compact", "nested_bis", "nested_anesnet", "nested_anesnet_clipped", "nested_all",
            "nested_bis_eeg", "nested_bis_drug", "nested_nogaps", "persistence", "cv_proposed")
PHASE_COMPARED = ("nested_xgb", "nested_xgb_compact", "nested_bis", "nested_anesnet", "nested_anesnet_clipped",
                  "persistence")
INPUT_VARIANTS = ("nested_bis", "nested_bis_eeg", "nested_bis_drug", "nested_all")
MAIN_BASELINES = ("nested_xgb", "nested_bis")


def summary(tag):
    with open(C.RUNS / f"{tag}.json") as f:
        return json.load(f)


def best(name, H, n=12):
    """Tag of the grid setting with the lowest validation MAE, and the validation MAE of all settings."""
    val = [summary(f"tune_{name}_H{H}_{k}")["val_MAE"] for k in range(n)]
    return f"tune_{name}_H{H}_{int(np.argmin(val))}", val


def select(f, H, with_anesnet):
    """Selection made on the validation patients of fold f and the tags of all models to be pooled."""
    gru, gru_val = best(f"nested{f}_gru", H)
    bis, _ = best(f"nested{f}_bis", H)
    gaps = f"nested{f}_gaps_H{H}"
    g, n = summary(gaps), summary(gru)
    # gap augmentation is adopted if it costs at most 0.01 on intact inputs and helps when the BIS module is lost
    adopt = (g["val_MAE"] - n["val_MAE"] <= 0.01) and \
            (g["val_MAE_bis_module_lost_60s"] < n["val_MAE_bis_module_lost_60s"])
    candidates = {"bis": summary(bis)["val_MAE"], "bis_eeg": summary(f"nested{f}_bis_eeg_H{H}")["val_MAE"],
                  "bis_drug": summary(f"nested{f}_bis_drug_H{H}")["val_MAE"], "bis_eeg_drug": n["val_MAE"],
                  "all": summary(f"nested{f}_all_H{H}")["val_MAE"]}
    inputs = min(candidates, key=candidates.get)
    xgb = summary("tuned_xgb_nested") if (C.RUNS / "tuned_xgb_nested.json").exists() else {}
    sel = {"gru_setting": n["cfg"], "gru_val": n["val_MAE"], "gru_checkpoint": n["chosen"],
           "bis_setting": {k: summary(bis)["cfg"][k] for k in ("width", "lr", "dropout")},
           "gap_val": g["val_MAE"], "gap_val_lost": g["val_MAE_bis_module_lost_60s"],
           "nogap_val_lost": n["val_MAE_bis_module_lost_60s"], "gap_adopted": bool(adopt),
           "input_val": candidates, "input_selected": inputs,
           "xgb_all": xgb.get(f"all_f{f}_H{H}"), "xgb_compact": xgb.get(f"compact_f{f}_H{H}"),
           "spread_of_12_gru_settings": [float(min(gru_val)), float(max(gru_val))]}
    own = gaps if adopt else gru                 # model with the proposed inputs chosen by the validation patients
    final = own if inputs == "bis_eeg_drug" else bis if inputs == "bis" else f"nested{f}_{inputs}_H{H}"
    tags = {"nested": final, "nested_proposed_inputs": own, "nested_nogaps": gru, "nested_gaps": gaps,
            "nested_bis": bis, "nested_bis_eeg": f"nested{f}_bis_eeg_H{H}",
            "nested_bis_drug": f"nested{f}_bis_drug_H{H}", "nested_all": f"nested{f}_all_H{H}",
            "nested_xgb": f"nested_xgb_all_f{f}_H{H}", "nested_xgb_compact": f"nested_xgb_compact_f{f}_H{H}",
            "cv_proposed": f"cv_proposed_f{f}_H{H}", "cv_xgb": f"cv_xgb_f{f}_H{H}", "cv_bis": f"cv_gru_bis_f{f}_H{H}",
            "persistence": f"cv_persistence_f{f}_H{H}"}
    if with_anesnet:
        tags["nested_anesnet"], _ = best(f"nested{f}_anesnet", H)
        sel["anesnet_setting"] = {k: summary(tags["nested_anesnet"])["cfg"][k] for k in ("depth", "mult", "lr")}
    return sel, tags


def fold_forecasts(tags, f, H):
    """Targets and test forecasts of one fold for every model whose forecasts exist."""
    z = {k: np.load(C.RUNS / f"{t}.npz") for k, t in tags.items() if (C.RUNS / f"{t}.npz").exists()}
    ref = z["nested_nogaps"]
    for k, a in z.items():
        assert np.array_equal(a["idx"], ref["idx"]), (k, f, H)
    return {"y": ref["y"].astype(float), "case": ref["case"], "idx": ref["idx"],
            **{k: a["yp"].astype(float) for k, a in z.items()}}


def pooled(d, subj, groups, parts, folds, H):
    def cat(k):
        return np.concatenate([parts[f][k] for f in folds])

    models = [k for k in parts[folds[0]] if k not in ("y", "case", "idx") and all(k in parts[f] for f in folds)]
    y, case, idx = cat("y"), cat("case"), cat("idx")
    fold = np.concatenate([np.full(len(parts[f]["y"]), f) for f in folds])
    pat = np.array([subj[int(c)] for c in case])
    ppf = np.array([groups[int(c)][0] for c in case])
    phase = phase_labels(d, case, d["win_start"][idx], H)
    P = {k: cat(k)[None] for k in models}
    if "nested_anesnet" in P:
        P["nested_anesnet_clipped"] = np.clip(P["nested_anesnet"], 0, 100)

    def fold_mae(k):
        return [float(np.mean(np.abs(P[k][0, fold == f] - y[fold == f]))) for f in folds]

    def sd(v):
        return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0

    def versus(a, names, mask=None):
        return {f"{a} - {k}": paired_difference(y, pat, P[a], P[k], mask=mask) for k in names if k in P}

    r = {"windows": len(y), "patients": int(len(np.unique(pat))),
         "MAE": {k: float(np.mean(np.abs(p[0] - y))) for k, p in P.items()},
         "RMSE": {k: float(np.sqrt(np.mean((p[0] - y) ** 2))) for k, p in P.items()},
         "fold_MAE": {k: fold_mae(k) for k in P},
         "fold_mean_sd": {k: [float(np.mean(fold_mae(k))), sd(fold_mae(k))] for k in P},
         "outside_0_100": {k: int(((p < 0) | (p > 100)).sum()) for k, p in P.items()},
         "range": {k: [float(p.min()), float(p.max())] for k, p in P.items()},
         "outside_cases": {k: int(len(np.unique(case[(p[0] < 0) | (p[0] > 100)]))) for k, p in P.items()},
         "MAE_outputs_clipped": {k: float(np.mean(np.abs(np.clip(p[0], 0, 100) - y))) for k, p in P.items()}}
    r["fold_scores"] = {}
    for k in P:
        s = [scores(y[fold == f], P[k][0, fold == f]) for f in folds]
        r["fold_scores"][k] = {}
        for m in ("MAE", "RMSE", "r", "band_acc"):
            v = [x[m] for x in s]
            r["fold_scores"][k][m] = [float(np.mean(v)), sd(v), float(min(v)), float(max(v))]
    r["fold_windows"] = [int((fold == f).sum()) for f in folds]
    r["folds"] = list(folds)
    r["propofol_inputs"] = {name: versus("nested_nogaps", INPUT_VARIANTS[:3], m)
                            for name, m in (("with", ppf), ("without", ~ppf))}
    unclassified = ~np.isin(phase, PHASES)
    r["unclassified"] = {"windows": int(unclassified.sum()), "cases": int(len(np.unique(case[unclassified])))}
    compared = [k for k in COMPARED if k in P]
    r["paired"] = versus("nested", compared)
    r["paired_nogaps_inputs"] = versus("nested_nogaps", INPUT_VARIANTS)
    r["folds_won"] = {k: int(sum(a < b for a, b in zip(fold_mae("nested"), fold_mae(k))))
                      for k in compared if k != "cv_proposed"}

    # difference in RMSE with a patient bootstrap
    inv = np.unique(pat, return_inverse=True)[1]
    n = np.bincount(inv).astype(float)
    w = patient_weights(len(n))

    def squared(k):
        return np.bincount(inv, (P[k][0] - y) ** 2)

    r["RMSE_diff"] = {}
    for k in MAIN_BASELINES:
        if k in P:
            a, b = squared("nested"), squared(k)
            boot = np.sqrt((w @ a) / (w @ n)) - np.sqrt((w @ b) / (w @ n))
            r["RMSE_diff"][k] = [float(np.sqrt(a.sum() / n.sum()) - np.sqrt(b.sum() / n.sum()))] + \
                np.percentile(boot, [2.5, 97.5]).tolist()

    r["phase"] = {}
    for ph in PHASES:
        m = phase == ph
        r["phase"][ph] = {"windows": int(m.sum()),
                          "MAE": {k: float(np.mean(np.abs(p[0, m] - y[m]))) for k, p in P.items()},
                          "paired": versus("nested", PHASE_COMPARED, m)}
    r["propofol"] = {name: {"windows": int(m.sum()), **versus("nested", MAIN_BASELINES, m)}
                     for name, m in (("with", ppf), ("without", ~ppf))}
    r["phase_propofol"] = {ph: versus("nested", MAIN_BASELINES, ppf & (phase == ph)) for ph in PHASES}
    return r


def report(H, r, sel):
    print(f"\nH={H}: {r['windows']} windows, {r['patients']} patients")
    print("  MAE", {k: round(v, 3) for k, v in sorted(r["MAE"].items())})
    print("  fold mean/sd", {k: (round(v[0], 3), round(v[1], 3)) for k, v in sorted(r["fold_mean_sd"].items())})
    print("  paired", {k: ci(v) for k, v in r["paired"].items()})
    print("  inputs (no gaps)", {k: ci(v) for k, v in r["paired_nogaps_inputs"].items()})
    print("  folds won", r["folds_won"], "RMSE diff", {k: [round(x, 3) for x in v] for k, v in r["RMSE_diff"].items()})
    print("  phase", {ph: {k: ci(x, 2) for k, x in v["paired"].items()} for ph, v in r["phase"].items()})
    print("  propofol", {g: {k: (ci(x) if isinstance(x, dict) else x) for k, x in v.items()}
                         for g, v in r["propofol"].items()})
    print("  phase, propofol data", {ph: {k: ci(x, 2) for k, x in v.items()} for ph, v in r["phase_propofol"].items()})
    print("  selection", {f: (s["gru_setting"]["width"], s["gru_setting"]["lr"], s["gru_setting"]["dropout"],
                              s["gru_checkpoint"], "gaps" if s["gap_adopted"] else "no gaps", s["input_selected"])
                          for f, s in sel.items()})


def main():
    d, subj, groups = load_arrays(), subjects(), drug_groups()
    # a fold is finished when its last network exists; the convolutional baseline is tuned in a later pass
    folds = [f for f in range(C.FOLDS) if (C.RUNS / f"nested{f}_all_H120.json").exists()]
    with_anesnet = [f for f in folds if (C.RUNS / f"tuned_nested{f}_anesnet.json").exists()]
    print("folds with GRU runs:", folds, "with AnesNet:", with_anesnet)
    if not folds:
        raise SystemExit("no finished fold: run scripts/train_networks.py --stage nested first")
    out = {"selection": {}, "pooled": {}}
    for H in C.HORIZONS:
        sel, parts = {}, {}
        for f in folds:
            sel[f], tags = select(f, H, f in with_anesnet)
            parts[f] = fold_forecasts(tags, f, H)
        out["selection"][str(H)] = sel
        out["pooled"][str(H)] = pooled(d, subj, groups, parts, folds, H)
        report(H, out["pooled"][str(H)], sel)
    a, b = out["pooled"]["30"]["paired"], out["pooled"]["120"]["paired"]
    out["growth_30_to_120"] = {k: growth(a[k], b[k]) for k in a if k in b}
    print("\ngrowth", {k: ci(v) for k, v in out["growth_30_to_120"].items()})
    dump("nested_cv.json", out)


if __name__ == "__main__":
    main()
