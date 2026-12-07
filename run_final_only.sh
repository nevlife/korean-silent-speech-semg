#!/usr/bin/env bash
# Shorter path (~25 min): skip dev CV and use the frozen ensemble configuration (frozen/ensemble_choice_FROZEN.json,
# produced by step 1-2 of run_all.sh). Trains the 3 final models on all dev and evaluates on test.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-.venv/bin/python} -I"; PYF="${PYF:-.venv-tsfm/bin/python} -I"
mkdir -p data results
[ -d data/segments ] || unzip -q -o dataset/segments.zip -d data || true
rm -f data/cache.npz
$PY src/prepare.py data/segments
$PY src/verify_leakage.py
$PY  src/riemann.py --mode final
$PY  src/inception.py final
$PYF src/mantis_ft.py --mode final
$PY src/evaluate.py frozen/ensemble_choice_FROZEN.json
