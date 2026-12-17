#!/usr/bin/env bash
# From the repository root with venv activated, on an idle sws02.
set -eu
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
exec python -u -m script.paper.toward-final.run --workers "${WORKERS:-24}" "$@"
