#!/usr/bin/env bash
set -eu
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
exec python -u -m script.paper.optimization.matched --workers "${WORKERS:-2}" "$@"
