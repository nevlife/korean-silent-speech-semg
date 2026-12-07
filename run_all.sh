#!/usr/bin/env bash
# Full reproduction of the final model (v3 ensemble): cleaning -> leakage checks -> dev CV of the 3 members
# -> ensemble selection (temperatures + subset, dev only) -> final training on all dev -> single test evaluation.
# Run from this folder. Needs dataset/segments.zip (the provided data) and the two virtual environments (README).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-.venv/bin/python} -I"          # main env  (requirements.lock.txt)
PYF="${PYF:-.venv-tsfm/bin/python} -I"   # Mantis env (requirements-tsfm.lock.txt)
mkdir -p data results
[ -d data/segments ] || unzip -q -o dataset/segments.zip -d data || true   # mukmul_15 CRC error / mukmul_16 are expected
rm -f data/cache.npz results/cv/cv_log.jsonl
# ---- 0. data cleaning, split, leakage checks ----
$PY src/prepare.py data/segments            # -> data/meta.csv (2,363 kept: dev 1,888 / test 475)
$PY src/verify_leakage.py                   # asserts: no dev<->test signal overlap, split by repetition
# ---- 1. dev-only 4-fold blocked CV (out-of-fold predictions) ----
$PY  src/riemann.py --mode cv
$PY  src/inception.py cv                    # 5 seeds x 4 folds  (~20 min)
$PYF src/mantis_ft.py --mode cv             # 3 seeds x 4 folds  (~40 min)
# ---- 2. ensemble selection on dev OOF: temperature per model + best subset by NLL ----
$PY src/ensemble_select.py mantisft_e100_lr0.0002_aug0.5_seeds0-1-2 d_incep_sample_e200_x5 riemann_log_128_logreg
# ---- 3. final training on all dev (rep 1-32), predict test (rep 33-40) once ----
$PY  src/riemann.py --mode final
$PY  src/inception.py final                 # also saves weights/inception_seed100{0..4}.pt
$PYF src/mantis_ft.py --mode final          # also saves weights/mantis_seed{0,1,2}.pt
# ---- 4. test evaluation with the selected ensemble ----
$PY src/evaluate.py results/cv/ensemble_choice.json
