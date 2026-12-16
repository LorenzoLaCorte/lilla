#!/usr/bin/env bash
# From the repository root with venv activated, on an idle sws02.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
exec python -u -m script.paper.toward-better-optimization.run --workers "${WORKERS:-24}" "$@"
