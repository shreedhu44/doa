"""Patient-grouped cross-validation folds of the cohort (data/folds.csv).

Every patient is held out in exactly one fold. Within a fold, 15% of the remaining patients are the validation patients
on which all choices for that fold are made; the others are the training patients. The assignment is the one used by
`doa.data.make_split` and depends only on the sorted patient identifiers and a fixed seed.

    python scripts/make_folds.py            # write data/folds.csv
    python scripts/make_folds.py --check    # compare the assignment with the stored file"""
import argparse
import csv

import _path  # noqa: F401
import numpy as np

from doa import config as C
from doa.data import cohort

FOLDS_CSV = C.ROOT / "data" / "folds.csv"


def assignment():
    """Rows (caseid, subjectid, role in fold 0, ..., role in fold 4), ordered by case."""
    table = cohort()
    patients = sorted({s for s, _ in table.values()})
    np.random.RandomState(0).shuffle(patients)
    role = {}
    for fold, held_out in enumerate(np.array_split(patients, C.FOLDS)):
        test = set(held_out.tolist())
        rest = [p for p in patients if p not in test]
        val = set(rest[:max(1, int(0.15 * len(rest)))])
        for p in patients:
            role[p, fold] = "test" if p in test else "val" if p in val else "train"
    return [[c, s] + [role[s, f] for f in range(C.FOLDS)] for c, (s, _) in sorted(table.items())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    check = ap.parse_args().check
    header = ["caseid", "subjectid"] + [f"fold{f}" for f in range(C.FOLDS)]
    rows = [[str(v) for v in r] for r in assignment()]
    if check:
        with open(FOLDS_CSV, newline="") as f:
            stored = list(csv.reader(f))
        assert stored == [header] + rows, "data/folds.csv differs from the regenerated assignment"
        print(f"data/folds.csv agrees with the regenerated assignment ({len(rows):,} cases)")
        return
    with open(FOLDS_CSV, "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    for k in range(C.FOLDS):
        held_out = {r[1] for r in rows if r[2 + k] == "test"}
        print(f"fold {k}: {len(held_out):,} held-out patients, {sum(r[2 + k] == 'test' for r in rows):,} cases")


if __name__ == "__main__":
    main()
