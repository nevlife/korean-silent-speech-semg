"""Member 3: Riemannian tangent-space features of 7 covariance matrices + logistic regression.

Usage: python src/riemann.py --mode cv|final
"""

import argparse
import os
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import N_CLASSES, load_clean, save_oof, save_test, seed_everything, splits  # noqa: E402

BANDS = [(1, 10), (10, 20), (20, 35), (35, 49)]
SOS = [butter(4, b, btype="band", fs=100, output="sos") for b in BANDS]


def fit_scale(X, idx):
    """Per-channel median |x| over the training segments."""
    return np.median(np.abs(np.concatenate([X[i] for i in idx], 0)), 0) + 1e-6


def compress(x, scale):
    z = x / scale
    return np.sign(z) * np.log1p(np.abs(z))


def signal_views(x):
    """Broadband, the 4 bands, and the first and second half: 7 (channels x time) arrays."""
    T = x.shape[1]
    views = [x] + [sosfiltfilt(sos, x, axis=1, padlen=min(3 * 13, T - 1)) for sos in SOS]
    return views + [x[:, : T // 2], x[:, T // 2 :]]


def features(X, loglen, tr, te):
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace

    scale = fit_scale(X, tr)
    views_tr = [signal_views(compress(X[i], scale).T) for i in tr]
    views_te = [signal_views(compress(X[i], scale).T) for i in te]
    F_tr, F_te = [], []
    for j in range(len(views_tr[0])):
        est = Covariances("oas")
        A = np.stack([est.transform(v[j][None])[0] for v in views_tr]) + 1e-6 * np.eye(5)
        B = np.stack([est.transform(v[j][None])[0] for v in views_te]) + 1e-6 * np.eye(5)
        ts = TangentSpace(metric="riemann").fit(A)
        F_tr.append(ts.transform(A))
        F_te.append(ts.transform(B))
    return np.hstack(F_tr + [loglen[tr]]), np.hstack(F_te + [loglen[te]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="cv", choices=["cv", "final"])
    p.add_argument("--tag", default="riemann_log_128_logreg")
    args = p.parse_args()
    seed_everything(0)
    D = load_clean("notch")
    X, y = D["X"], D["y"]
    loglen = np.log([len(x) for x in X])[:, None]
    prob = np.zeros((len(y), N_CLASSES))
    for tr, va in splits(D, args.mode):
        F_tr, F_va = features(X, loglen, tr, va)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))
        model.fit(F_tr, y[tr])
        prob[va] = model.predict_proba(F_va)
    if args.mode == "final":
        save_test(args.tag, prob[D["split"] == "test"])
    else:
        dev = D["split"] == "dev"
        save_oof(args.tag, y[dev], prob[dev], args)


if __name__ == "__main__":
    main()
