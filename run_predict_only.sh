#!/usr/bin/env bash
# No training (~2 min): load the trained final weights in weights/ and evaluate on test.
# Gives exactly the reported numbers regardless of GPU-level non-determinism in training.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-.venv/bin/python} -I"; PYF="${PYF:-.venv-tsfm/bin/python} -I"
mkdir -p data results
[ -d data/segments ] || unzip -q -o dataset/segments.zip -d data || true
rm -f data/cache.npz
$PY src/prepare.py data/segments
$PY  src/riemann.py --mode final            # no neural network: refit on dev (deterministic, ~1 min)
$PY  src/inception.py predict
$PYF src/mantis_ft.py --mode predict
$PY src/evaluate.py frozen/ensemble_choice_FROZEN.json
