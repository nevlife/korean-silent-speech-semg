"""Scores the frozen ensemble on the test set: metrics, bootstrap 95 % intervals, per-word F1, confusions.

Usage: python src/evaluate.py frozen/ensemble_choice_FROZEN.json
Writes results/final/test_results.json and results/final/confusion_test.png.
"""

import json
import os
import sys

import matplotlib
import numpy as np
from scipy.special import log_softmax
from sklearn.metrics import classification_report, confusion_matrix, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FINAL, N_CLASSES, PRED, load_clean, metrics  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = np.arange(N_CLASSES)


def member_log_probs(name, T):
    p = np.load(f"{PRED}/test_{name}.npy")
    return log_softmax(np.log(np.clip(p / p.sum(1, keepdims=True), 1e-9, 1)) / T, 1)


def bootstrap_ci(y, pred, n=2000):
    rng = np.random.default_rng(0)
    B = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        f1 = f1_score(y[i], pred[i], average="macro", labels=LABELS, zero_division=0)
        B.append([(pred[i] == y[i]).mean(), f1])
    B = np.array(B)
    return {
        "acc": np.percentile(B[:, 0], [2.5, 97.5]).tolist(),
        "macro_f1": np.percentile(B[:, 1], [2.5, 97.5]).tolist(),
    }


def plot_confusion(cm, words, acc, path):
    fig, ax = plt.subplots(figsize=(16, 14))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(N_CLASSES))
    ax.set_yticks(range(N_CLASSES))
    ax.set_xticklabels(words, rotation=90, fontsize=7)
    ax.set_yticklabels(words, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Test confusion matrix (row-normalised), acc={acc:.3f}")
    plt.tight_layout()
    plt.savefig(path, dpi=120)


def main():
    cfg = json.load(open(sys.argv[1]))
    D = load_clean("notch")
    y = D["y"][D["split"] == "test"]
    words = D["words"]
    members = {n: member_log_probs(n, cfg["T"][n]) for n in cfg["subset"]}
    ens = np.exp(log_softmax(np.mean(list(members.values()), 0), 1))
    pred = ens.argmax(1)
    out = {
        "n_test": int(len(y)),
        "ensemble": metrics(y, ens),
        "single_models": {n: metrics(y, np.exp(lp)) for n, lp in members.items()},
        "ci95": bootstrap_ci(y, pred),
    }
    report = classification_report(
        y, pred, labels=LABELS, target_names=words, output_dict=True, zero_division=0
    )
    out["per_class_f1"] = {w: report[w]["f1-score"] for w in words}
    cm = confusion_matrix(y, pred, labels=LABELS)
    pairs = [
        (words[i], words[j], int(cm[i, j]))
        for i in LABELS
        for j in LABELS
        if i != j and cm[i, j] > 0
    ]
    out["top_confusions"] = sorted(pairs, key=lambda t: -t[2])[:15]
    with open(f"{FINAL}/test_results.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    plot_confusion(cm, words, out["ensemble"]["acc"], f"{FINAL}/confusion_test.png")

    print("ensemble:", " ".join(f"{k}={v:.4f}" for k, v in out["ensemble"].items()))
    print(
        "95% CI acc",
        np.round(out["ci95"]["acc"], 4),
        "macro_f1",
        np.round(out["ci95"]["macro_f1"], 4),
    )
    for n, r in out["single_models"].items():
        print(f"  {n:42s} acc={r['acc']:.4f} macro_f1={r['macro_f1']:.4f}")
    print("top confusions:", out["top_confusions"][:8])


if __name__ == "__main__":
    main()
