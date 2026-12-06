"""Choose the test recordings for the replay test.

Takes recordings that only have the second remifentanil rate track, the recordings with the longest BIS dropouts
(120-1800 s, not counting the first and last 10 min) and ten random ones. Needs `scripts/build_dataset.py`; the
VitalDB track list is downloaded once to the cache folder. Writes results/replay_cases.txt:

    python analysis/replay_cases.py
    python scripts/replay_test.py --case-ids $(cat results/replay_cases.txt)"""
import numpy as np

from _common import RESULTS, case_spans, case_tracks
from doa import config as C
from doa.data import cohort, load_arrays

EDGE = 600                 # seconds ignored at both ends of a recording
FIRST_RATE, SECOND_RATE = next(names for names, channel in C.NUMERIC if channel == "rftn_rate")


def dropouts(bis):
    """(longest run without a valid BIS, number of such runs of at least 60 s) in seconds."""
    bad = np.r_[False, np.isnan(bis) | (bis < 0) | (bis > 100), False]
    edge = np.flatnonzero(np.diff(bad.astype(int)))
    length = edge[1::2] - edge[::2]
    return (int(length.max()) if len(length) else 0, int((length >= 60).sum()))


def main():
    tracks = case_tracks()
    test = sorted(c for c, (_, p) in cohort().items() if p == "test")
    d = load_arrays()
    second_track = [c for c in test if FIRST_RATE not in tracks[c] and SECOND_RATE in tracks[c]]
    runs, in_test = {}, set(test)
    for a, b in zip(*case_spans(d["CASE"])):
        c = int(d["CASE"][a])
        if c in in_test:
            runs[c] = dropouts(np.asarray(d["BIS"][a + EDGE:b - EDGE]))
    by_longest = sorted(runs.items(), key=lambda item: -item[1][0])
    dropout = [c for c, (longest, _) in by_longest if 120 <= longest <= 1800][:8]
    random = sorted(np.random.default_rng(1).choice(test, 10, replace=False).tolist())
    print("second remifentanil track", len(second_track), second_track)
    print("dropout", [(c, runs[c]) for c in dropout])
    print("random", random)
    ids = list(dict.fromkeys(second_track[:6] + dropout + random))
    print(len(ids))
    (RESULTS / "replay_cases.txt").write_text(" ".join(map(str, ids)))


if __name__ == "__main__":
    main()
