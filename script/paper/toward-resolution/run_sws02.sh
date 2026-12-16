#!/usr/bin/env bash
# Run from the Lilla root with its Python environment active.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
case "${1:-}" in
    --plan|--check|"") ;;
    *) echo "Usage: bash $0 [--plan|--check]" >&2; exit 1 ;;
esac
if (( $# > 1 )); then exit 1; fi

drivers=(run_optimistic_fault_controls run_metropolitan_interplay_40km run_trapped_ion_single_photon)
workers=(6 8 10)
pids=()
for i in 0 1 2; do
    nice -n 10 python -u -m "script.paper.toward-resolution.${drivers[i]}" \
        --workers "${workers[i]}" --coverage "${COVERAGE:-0.99}" --max-horizon 1048576 "$@" &
    pids+=("$!")
done

status=0
for i in 0 1 2; do
    code=0
    wait "${pids[i]}" || code=$?
    echo "${drivers[i]} exited with $code"
    if (( code == 2 && status == 0 )); then
        status=2
    elif (( code != 0 && code != 2 )); then
        status=1
    fi
done
if [[ "${1:-}" != --plan && "$status" != 1 ]]; then
    python -m script.paper.toward-resolution.supplement --coverage "${COVERAGE:-0.99}" || exit 1
fi
exit "$status"
