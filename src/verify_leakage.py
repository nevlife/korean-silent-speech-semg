"""Leakage checks on the final split. Exits with an assertion error if any check fails."""

import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_clean  # noqa: E402

WINDOW = 8


def shared_window_pairs(X, split):
    """Pairs of segments that share any identical WINDOW x 5-channel window, across and within splits."""
    index = collections.defaultdict(set)
    for i, x in enumerate(X):
        q = np.round(x, 5)
        for s in range(len(q) - WINDOW + 1):
            index[q[s : s + WINDOW].tobytes()].add(i)
    cross, within = set(), set()
    for v in index.values():
        v = sorted(v)
        for a in v:
            for b in v:
                if a < b:
                    (cross if split[a] != split[b] else within).add((a, b))
    return cross, within


def main():
    D = load_clean("raw")
    sp, rep, y = D["split"], D["rep"], D["y"]
    assert (rep[sp == "test"] >= 33).all() and (rep[sp == "dev"] <= 32).all(), "split by repetition"
    assert len(set(D["name"])) == len(D["name"]), "duplicate file in index"
    assert max(len(x) for x in D["X"]) < 400, "session-length recording still present"
    cross, within = shared_window_pairs(D["X"], sp)
    print(
        "dev/test:",
        (sp == "dev").sum(),
        (sp == "test").sum(),
        "| test classes:",
        len(set(y[sp == "test"])),
    )
    print(
        "pairs sharing an identical 8-sample window  dev<->test:",
        len(cross),
        " within:",
        len(within),
    )
    assert not cross, "signal overlap between dev and test"
    print("dev fold sizes:", np.bincount(D["fold"][sp == "dev"]))
    print("ALL LEAKAGE CHECKS PASSED")


if __name__ == "__main__":
    main()
