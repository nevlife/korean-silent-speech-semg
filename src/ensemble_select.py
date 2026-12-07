"""Chooses the ensemble on dev out-of-fold predictions only: one temperature per model, then the subset with the
lowest NLL of the averaged log-probabilities. Also reports a nested estimate (choice on 3 folds, score on the 4th).

Usage: python src/ensemble_select.py TAG... -> results/cv/ensemble_choice.json
"""

import itertools
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CVDIR, N_CLASSES, PRED, load_clean, metrics  # noqa: E402


def log_probs(path):
    p = np.load(path)
    return np.log(np.clip(p / p.sum(1, keepdims=True), 1e-9, 1))


def nll(z, y):
    return -log_softmax(z, 1)[np.arange(len(y)), y].mean()


def fit_temperature(z, y):
    return minimize_scalar(lambda T: nll(z / T, y), bounds=(0.05, 20), method="bounded").x


def combine(logit, subset, idx, T):
    return np.mean([log_softmax(logit[n][idx] / T[n], 1) for n in subset], 0)


def main():
    names = sys.argv[1:]
    D = load_clean("notch")
    dev = np.where(D["split"] == "dev")[0]
    y, fold = D["y"][dev], D["fold"][dev]
    logit = {n: log_probs(f"{PRED}/oof_{n}.npy") for n in names}
    subsets = [c for r in range(1, len(names) + 1) for c in itertools.combinations(names, r)]
    everything = np.arange(len(y))

    T = {n: fit_temperature(logit[n], y) for n in names}
    scores = []
    for c in subsets:
        z = combine(logit, c, everything, T)
        scores.append((nll(z, y), (z.argmax(1) == y).mean(), c))
    scores.sort(key=lambda t: t[0])
    print("top combinations by OOF NLL:")
    for score, acc, c in scores[:8]:
        print(f"  nll={score:.4f} acc={acc:.4f} {c}")
    for n in names:
        print(f"  single {n:45s} acc={(logit[n].argmax(1) == y).mean():.4f} T={T[n]:.3f}")

    prob = np.zeros((len(y), N_CLASSES))
    for k in range(4):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        Tk = {n: fit_temperature(logit[n][tr], y[tr]) for n in names}
        best = min(subsets, key=lambda c: nll(combine(logit, c, tr, Tk), y[tr]))
        prob[te] = np.exp(log_softmax(combine(logit, best, te, Tk), 1))
        print(f"  fold {k}: chosen {best}")
    nested = metrics(y, prob)
    print("nested estimate:", " ".join(f"{k}={v:.4f}" for k, v in nested.items()))
    best = scores[0][2]
    with open(f"{CVDIR}/ensemble_choice.json", "w") as f:
        json.dump(dict(subset=list(best), T={n: T[n] for n in best}, nested_cv=nested), f, indent=1)


if __name__ == "__main__":
    main()
