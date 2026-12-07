"""Paths, cleaned data, splits, metrics, seeding and result files shared by every script."""

import csv
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_all  # noqa: E402

N_CLASSES = 60
PRED = "results/preds"
CVDIR = "results/cv"
FINAL = "results/final"
MODELS = "weights"  # trained final models, committed so that run_predict_only.sh needs no training
for _d in (PRED, CVDIR, FINAL, MODELS):
    os.makedirs(_d, exist_ok=True)


def seed_everything(s=0):
    random.seed(s)
    np.random.seed(s)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_clean(signal="notch"):
    """Kept samples of data/meta.csv (written by prepare.py)."""
    words, reps, labels, raw, notch = load_all(None, cache="data/cache.npz")
    meta = list(csv.DictReader(open("data/meta.csv")))
    keep = [int(m["idx"]) for m in meta if m["status"] == "keep"]
    source = notch if signal == "notch" else raw
    return dict(
        words=words,
        X=[source[i] for i in keep],
        y=np.array([labels[i] for i in keep]),
        rep=np.array([reps[i] for i in keep]),
        split=np.array([meta[i]["split"] for i in keep]),
        fold=np.array([int(meta[i]["fold"]) for i in keep]),
        name=[f"{words[labels[i]]}_{reps[i]:02d}" for i in keep],
    )


def splits(D, mode):
    """(train, held-out) index pairs: the 4 blocked dev folds for "cv", all dev -> test otherwise."""
    dev = np.where(D["split"] == "dev")[0]
    if mode == "cv":
        return [(dev[D["fold"][dev] != k], dev[D["fold"][dev] == k]) for k in range(4)]
    return [(dev, np.where(D["split"] == "test")[0])]


def metrics(y, prob, n_classes=N_CLASSES):
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        cohen_kappa_score,
        f1_score,
        log_loss,
        top_k_accuracy_score,
    )

    pred = prob.argmax(1)
    lab = np.arange(n_classes)
    return dict(
        acc=accuracy_score(y, pred),
        bal_acc=balanced_accuracy_score(y, pred),
        macro_f1=f1_score(y, pred, average="macro", labels=lab, zero_division=0),
        kappa=cohen_kappa_score(y, pred),
        top3=top_k_accuracy_score(y, prob, k=3, labels=lab),
        top5=top_k_accuracy_score(y, prob, k=5, labels=lab),
        nll=log_loss(y, np.clip(prob, 1e-7, 1), labels=lab),
    )


def save_oof(tag, y_dev, prob_dev, args):
    """Dev out-of-fold probabilities, their metrics, and one line in results/cv/cv_log.jsonl."""
    r = metrics(y_dev, prob_dev)
    np.save(f"{PRED}/oof_{tag}.npy", prob_dev)
    print(tag, " ".join(f"{k}={v:.4f}" for k, v in r.items()), flush=True)
    with open(f"{CVDIR}/cv_log.jsonl", "a") as f:
        f.write(json.dumps(dict(tag=tag, args=vars(args), cv=r)) + "\n")


def save_test(tag, prob_test):
    np.save(f"{PRED}/test_{tag}.npy", prob_test)
    print("saved test probabilities", tag, flush=True)
