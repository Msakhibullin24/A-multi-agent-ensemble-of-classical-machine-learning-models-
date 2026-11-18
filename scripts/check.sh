#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -m ruff check --select E9,F src/mae.py src/experiment.py src/figures.py tests
python -m unittest discover -s tests -v
