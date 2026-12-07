"""Cleans the dataset and writes the split to data/meta.csv.

Usage: python src/prepare.py data/segments
"""

import collections
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_all  # noqa: E402

CACHE = "data/cache.npz"
MAX_LEN = 400  # word segments are 30-335 samples; longer files are whole-session recordings
TEST_FROM = 33
WINDOW = 8


def find(parent, a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


def overlap_groups(raw, keep):
    """Groups of segments that share at least 5 identical WINDOW x 5-channel windows (union-find)."""
    index = collections.defaultdict(set)
    for i in np.where(keep)[0]:
        q = np.round(raw[i], 5)
        for s in range(len(q) - WINDOW + 1):
            index[q[s : s + WINDOW].tobytes()].add(i)
    shared = collections.Counter()
    for v in index.values():
        if 1 < len(v) < 50:
            v = sorted(v)
            for a in v[1:]:
                shared[(v[0], a)] += 1
    parent = list(range(len(raw)))
    for (a, b), c in shared.items():
        if c >= 5:
            parent[find(parent, a)] = find(parent, b)
    groups = collections.defaultdict(list)
    for i in np.where(keep)[0]:
        groups[find(parent, i)].append(i)
    return [g for g in groups.values() if len(g) > 1]


def split_of(rep):
    if rep >= TEST_FROM:
        return "test", -1
    return "dev", (rep - 1) // 8


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "data/segments"
    words, reps, labels, raw, _ = load_all(root, cache=CACHE)
    n = len(raw)
    length = np.array([len(x) for x in raw])
    keep = length <= MAX_LEN
    reason = [f"full-session recording (len={length[i]})" if not keep[i] else "" for i in range(n)]
    for g in overlap_groups(raw, keep):
        assert len({labels[i] for i in g}) == 1, "overlap between different words"
        g = sorted(g, key=lambda i: reps[i])
        for i in g[1:]:
            keep[i] = False
            reason[i] = f"overlaps {words[labels[g[0]]]}_{reps[g[0]]:02d}"

    os.makedirs("data", exist_ok=True)
    with open("data/meta.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "word", "label", "rep", "length", "status", "reason", "split", "fold"])
        for i in range(n):
            sp, fo = split_of(reps[i])
            status = "keep" if keep[i] else "drop"
            w.writerow(
                [i, words[labels[i]], labels[i], reps[i], length[i], status, reason[i], sp, fo]
            )

    sp = np.array([split_of(r)[0] for r in reps])
    print("files loaded:", n, "| kept:", keep.sum(), "| dropped:", (~keep).sum())
    for i in np.where(~keep)[0]:
        print("  drop", f"{words[labels[i]]}_{reps[i]:02d}", "-", reason[i])
    print("dev:", (keep & (sp == "dev")).sum(), "test:", (keep & (sp == "test")).sum())
    for part in ("dev", "test"):
        per_class = collections.Counter(labels[keep & (sp == part)])
        print(f"{part} per-class min/max:", min(per_class.values()), max(per_class.values()))


if __name__ == "__main__":
    main()
