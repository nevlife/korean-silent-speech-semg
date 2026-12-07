"""Exact McNemar test of the frozen ensemble against each member on the saved test predictions. Changes nothing.

Usage: python src/mcnemar_test.py frozen/ensemble_choice_FROZEN.json -> results/checks/mcnemar.json
"""

import json
import os
import sys

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_clean  # noqa: E402
from evaluate import member_log_probs  # noqa: E402


def main():
    cfg = json.load(open(sys.argv[1]))
    D = load_clean("notch")
    y = D["y"][D["split"] == "test"]
    members = {n: member_log_probs(n, cfg["T"][n]) for n in cfg["subset"]}
    ens_ok = np.mean(list(members.values()), 0).argmax(1) == y
    res = {}
    for n, lp in members.items():
        ok = lp.argmax(1) == y
        only_ens = int((ens_ok & ~ok).sum())
        only_member = int((~ens_ok & ok).sum())
        p = (
            binomtest(only_ens, only_ens + only_member, 0.5).pvalue
            if only_ens + only_member
            else 1.0
        )
        res[n] = dict(
            ens_acc=float(ens_ok.mean()),
            member_acc=float(ok.mean()),
            only_ensemble_right=only_ens,
            only_member_right=only_member,
            p_exact=float(p),
        )
        print(
            f"ensemble {ens_ok.mean():.4f} vs {n:42s} {ok.mean():.4f} | {only_ens:3d} vs {only_member:3d} | p={p:.4g}"
        )
    os.makedirs("results/checks", exist_ok=True)
    with open("results/checks/mcnemar.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
