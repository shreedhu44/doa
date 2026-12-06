"""Cohort flow, availability of drug data, anesthetic technique and use of the alternative tracks.

Combines the VitalDB case and track lists (downloaded once to the cache folder) with the per-second arrays of
`scripts/build_dataset.py`. Recordings that hold the required tracks but no window with a quality-passed label are
not part of the cohort; they are listed in data/cases_without_window.csv. Writes results/cohort_flow.json and
data/case_groups.csv; the latter is read by the analyses that stratify by the availability of propofol pump data.

    python analysis/cohort_flow.py"""
import collections
import csv
import io
import json

import numpy as np

from _common import CASE_GROUPS, RESULTS, case_spans, case_tracks, vitaldb_table
from doa import config as C
from doa.data import cohort

REQUIRED = {       # a recording needs at least one track of every group
    "bis": ["BIS/BIS"],
    "eeg": ["BIS/EEG1_WAV", "BIS/EEG2_WAV"],
    "ecg": ["SNUADC/ECG_II", "SNUADC/ECG_V5"],
    "spo2": ["Solar8000/PLETH_SPO2", "SNUADC/PLETH"],
    "bp": ["Solar8000/ART_MBP", "Solar8000/NIBP_MBP", "Solar8000/ART_SBP"],
    "drug": ["Orchestra/PPF20_RATE", "Orchestra/PPF20_CE", "Orchestra/RFTN20_RATE", "Orchestra/RFTN20_CE",
             "Orchestra/RFTN50_RATE"],
}
EXCLUSION_ORDER = ["bis", "eeg", "drug", "ecg", "spo2", "bp"]
VOLATILE = ("Primus/EXP_SEVO", "Primus/EXP_DES", "Primus/INSP_SEVO", "Primus/INSP_DES", "Primus/MAC")
PUMP_CHANNELS = ("ppf_rate", "ppf_ce", "rftn_rate", "rftn_ce")
NO_WINDOW = C.ROOT / "data" / "cases_without_window.csv"


def number(v):
    return float(v) if v not in ("", None) else np.nan


def describe(cases, info):
    """Demographics of a set of cases from the VitalDB case list."""
    cases = list(cases)
    age = np.array([number(info[c]["age"]) for c in cases])
    bmi = np.array([number(info[c]["bmi"]) for c in cases])
    hours = np.array([(number(info[c]["aneend"]) - number(info[c]["anestart"])) / 3600 for c in cases])
    return {"n": len(cases), "age": [float(np.nanmean(age)), float(np.nanstd(age))],
            "male": float(np.mean([info[c]["sex"] == "M" for c in cases])),
            "bmi": [float(np.nanmean(bmi)), float(np.nanstd(bmi))],
            "anesthesia_h": [float(np.nanmedian(hours)), float(np.nanpercentile(hours, 25)),
                             float(np.nanpercentile(hours, 75))],
            "ane_type": dict(collections.Counter(info[c]["ane_type"] for c in cases)),
            "department": dict(collections.Counter(info[c]["department"] for c in cases).most_common(6)),
            "emergency": float(np.mean([info[c]["emop"] == "1" for c in cases]))}


def main():
    case = np.asarray(np.load(C.ARRAYS / "CASE.npy", mmap_mode="r"))
    num = np.load(C.ARRAYS / "NUM.npy", mmap_mode="r")
    cut, _ = case_spans(case)
    built = case[cut].astype(int).tolist()
    part = {c: p for c, (_, p) in cohort().items()}
    with open(NO_WINDOW, newline="") as f:
        no_window = {int(r["caseid"]) for r in csv.DictReader(f)}
    screened = set(part) | no_window                   # recordings that were read and searched for valid windows
    info = {int(r["caseid"]): r for r in csv.DictReader(io.StringIO(vitaldb_table("cases")))}
    tracks = case_tracks()

    def has(c, names):
        return any(t in tracks[c] for t in names)

    def count(condition):
        return sum(1 for c in part if condition(c))

    qualified = {c for c in info if all(has(c, names) for names in REQUIRED.values())}

    # pump data: a case has it if the rate or the effect-site concentration is ever non-zero
    peak = {k: np.maximum.reduceat(np.abs(np.asarray(num[:, C.NUM_CHANNELS.index(k)])), cut) for k in PUMP_CHANNELS}
    ppf = dict(zip(built, (peak["ppf_rate"] > 0) | (peak["ppf_ce"] > 0)))
    rftn = dict(zip(built, (peak["rftn_rate"] > 0) | (peak["rftn_ce"] > 0)))

    def group(c):
        if ppf[c] and rftn[c]:
            return "propofol+remifentanil"
        return "propofol only" if ppf[c] else "remifentanil only" if rftn[c] else "no pump data"

    groups = sorted(set(map(group, part)))
    out = {"vitaldb_cases": len(info), "with_required_tracks": len(qualified), "built": len(screened),
           "with_valid_window": len(part), "no_valid_window": len(no_window)}
    out["drug_data"] = {p: dict(collections.Counter(group(c) for c in part if part[c] == p or p == "all"))
                        for p in ("all", "train", "val", "test")}
    out["volatile_track_by_group"] = {g: [sum(has(c, VOLATILE) for c in part if group(c) == g),
                                          count(lambda c: group(c) == g)] for g in groups}
    out["ane_type"] = {g: dict(collections.Counter(info[c]["ane_type"] for c in part if group(c) == g))
                       for g in groups}

    def both(a, b):
        return count(lambda c: a in tracks[c] and b in tracks[c])

    def second_only(a, b):
        return count(lambda c: a not in tracks[c] and b in tracks[c])

    candidates = {channel: names for names, channel in C.NUMERIC}      # first and alternative track of a channel
    rftn_rate, hr, mbp = candidates["rftn_rate"], candidates["hr"], candidates["map"]
    out["fallback"] = {"rftn50_only": second_only(*rftn_rate), "both_rftn_rate_tracks": both(*rftn_rate),
                       "hr_both": both(*hr), "hr_alt_only": second_only(*hr),
                       "map_both": both(*mbp), "map_alt_only": second_only(*mbp)}

    excluded = set(info) - qualified
    out["included"] = describe(part, info)
    out["excluded_missing_tracks"] = describe(excluded, info)
    out["excluded_no_valid_window"] = describe(no_window, info)
    out["not_built"] = sorted(qualified - screened)
    out["excluded_missing_group"] = {g: sum(1 for c in excluded if not has(c, names)) for g, names in REQUIRED.items()}
    left, sequence = set(info), {}
    for g in EXCLUSION_ORDER:
        kept = {c for c in left if has(c, REQUIRED[g])}
        sequence[g] = len(left) - len(kept)
        left = kept
    out["sequential_exclusion"] = sequence
    out["after_sequence"] = len(left)

    text = json.dumps(out, indent=1, default=str)
    (RESULTS / "cohort_flow.json").write_text(text)
    print(text)
    with open(CASE_GROUPS, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["caseid", "propofol", "remifentanil", "volatile"])
        w.writerows([c, int(ppf[c]), int(rftn[c]), int(has(c, VOLATILE))] for c in built if c in part)


if __name__ == "__main__":
    main()
