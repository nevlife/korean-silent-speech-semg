"""Reads the word segments: column 0 is time (0.01 s steps), 1-5 raw and 6-10 notch-filtered channels."""

import glob
import os
import re

import numpy as np

# mukmul_15 fails the archive CRC (corrupted text); mukmul_16 cannot be extracted at all.
EXCLUDE = {"mukmul_15"}


def load_file(path):
    rows = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) != 11:
                continue
            try:
                rows.append([float(x) for x in p])
            except ValueError:
                continue
    a = np.asarray(rows, dtype=np.float64)
    # A file can hold several measurements; only the last one (after the last t = 0) is valid.
    zeros = np.where(a[:, 0] == 0.0)[0]
    start = zeros[-1] if len(zeros) else 0
    a = a[start:]
    return a[:, 0], a[:, 1:6].astype(np.float32), a[:, 6:11].astype(np.float32)


def list_files(root):
    items = []
    for wdir in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(wdir):
            continue
        word = os.path.basename(wdir)
        for fp in sorted(glob.glob(os.path.join(wdir, "*.txt"))):
            name = os.path.basename(fp)[:-4]
            if name in EXCLUDE:
                continue
            rep = int(re.findall(r"_(\d+)$", name)[0])
            items.append((word, rep, fp))
    return items


def load_all(root, cache=None):
    if cache and os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return d["words"].tolist(), d["reps"], d["labels"], list(d["raw"]), list(d["notch"])
    items = list_files(root)
    words = sorted({w for w, _, _ in items})
    widx = {w: i for i, w in enumerate(words)}
    reps, labels, raw, notch = [], [], [], []
    for w, r, fp in items:
        _, x_raw, x_notch = load_file(fp)
        reps.append(r)
        labels.append(widx[w])
        raw.append(x_raw)
        notch.append(x_notch)
    reps = np.array(reps)
    labels = np.array(labels)
    if cache:
        np.savez(
            cache,
            words=np.array(words),
            reps=reps,
            labels=labels,
            raw=np.array(raw, dtype=object),
            notch=np.array(notch, dtype=object),
        )
    return words, reps, labels, raw, notch
