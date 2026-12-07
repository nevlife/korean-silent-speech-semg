"""Near-duplicate check between dev and test, beyond the exact-window check of prepare.py.

For each segment, the most similar segment of a reference set at any time shift:
similarity = max over lags of sum_c xcorr(a_c, b_c) / sqrt(sum_c |a_c|^2 * sum_c |b_c|^2), 1.0 for a shifted,
rescaled copy. Test -> dev is compared with dev fold 3 -> folds 0-2. Uses signals only.

Usage: python src/near_dup_check.py [notch|raw] -> results/checks/near_dup_check_<signal>.json
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_clean  # noqa: E402

N_FFT = 2 * 352
THRESHOLDS = (0.8, 0.9, 0.95, 0.99)


def spectra(X, idx):
    F = np.zeros((len(idx), 5, N_FFT // 2 + 1), np.complex128)
    E = np.zeros(len(idx))
    for j, i in enumerate(idx):
        x = X[i].astype(np.float64)
        x = x - x.mean(0)
        F[j] = np.fft.rfft(x.T, N_FFT)
        E[j] = (x**2).sum()
    return F, E


def best_match(X, query, ref):
    Fq, Eq = spectra(X, query)
    Fr, Er = spectra(X, ref)
    sim = np.zeros(len(query))
    arg = np.zeros(len(query), int)
    for j in range(len(query)):
        xc = np.fft.irfft(Fr * np.conj(Fq[j])[None], N_FFT).sum(1)  # (n_ref, lags), channels summed
        s = xc.max(1) / np.sqrt(Eq[j] * Er + 1e-12)
        arg[j] = s.argmax()
        sim[j] = s[arg[j]]
    return sim, np.asarray(ref)[arg]


def percentiles(s):
    return {p: float(np.percentile(s, p)) for p in (50, 90, 99, 100)}


def counts_above(s):
    return {str(t): int((s >= t).sum()) for t in THRESHOLDS}


def main():
    signal = sys.argv[1] if len(sys.argv) > 1 else "notch"
    D = load_clean(signal)
    sp, fold, y, name = D["split"], D["fold"], D["y"], D["name"]
    dev, test = np.where(sp == "dev")[0], np.where(sp == "test")[0]
    s_test, m_test = best_match(D["X"], test, dev)
    s_ref, _ = best_match(D["X"], dev[fold[dev] == 3], dev[fold[dev] != 3])
    top = sorted(zip(s_test, test, m_test), reverse=True)[:10]
    out = dict(
        signal=signal,
        test_to_dev=percentiles(s_test),
        devfold3_to_dev012=percentiles(s_ref),
        n_test_above=counts_above(s_test),
        n_devref_above=counts_above(s_ref),
        top_test_pairs=[
            dict(test=name[a], dev=name[b], sim=float(s), same_word=bool(y[a] == y[b]))
            for s, a, b in top
        ],
    )
    os.makedirs("results/checks", exist_ok=True)
    with open(f"results/checks/near_dup_check_{signal}.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
