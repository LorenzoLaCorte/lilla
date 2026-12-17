"""Run reproducible Bayesian searches and validate finalists on either or both manuscript grids."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import logging
import multiprocessing
import os
from pathlib import Path
import time
from datetime import timedelta

from script.paper import RUNS
from script.paper.run_metropolitan_interplay_40km import FIDELITIES, MULTIPLIERS
from script.paper.run_trapped_ion_single_photon import ALPHAS
from src.optimization.gp_asymmetric_x_state import atomic_json
from src.scripts.run_interplay import Point, describe_point, write_csv
from .validation import CAP, COVERAGE, validate
from .plot import export
from .search import BATCH, POOL, SEED, controls, make_run, report, search, study_for

DEFAULT = RUNS / "toward-final"
NAMES = ("metropolitan", "ion-calibrated")


def grid(name):
    ions = name == "ion-calibrated"
    fidelities = [1-a for a in reversed(ALPHAS)] if ions else FIDELITIES
    for multiplier in MULTIPLIERS:
        for f in fidelities:
            yield Point(f, 1, memory_multiplier=float(multiplier))
    for multiplier in MULTIPLIERS[1:]:
        if ions and multiplier > 64:
            continue
        for f in fidelities:
            yield Point(f, multiplier)


def cell(name, point, args):
    logging.disable(logging.WARNING)
    start = time.monotonic()
    label = f"F{point.fidelity:g}-speed{point.speed}-memory{point.memory_multiplier:g}"
    folder = args.output_dir/name/label
    study = study_for(name, folder, args.gp_shots, args.max_horizon)
    info = describe_point(study, point)
    info["sweep_axis"] = "rate" if point.speed > 1 else "memory" if point.memory_multiplier > 1 else "both"
    run = make_run(study, point, folder, args.coverage, args.seed)
    info.update(metric=run.score_field, folder=label)
    try:
        references = controls(run, study.ions)
        search(run, args.gp_shots, references)
        result = report(run, references, info)
        for field in ("best_score", "best_protocol", "best_cutoff_bins"):
            result["screen_"+field] = result.pop(field)
        final = study_for(name, folder, args.gp_shots, CAP)
        result.update(validate(final, point, run, references, folder))
    finally:
        run.input_distribution.cache_clear()
    result["invocation_seconds"] = time.monotonic()-start
    return name, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--study", choices=(*NAMES, "both"), default="both")
    parser.add_argument("--gp-shots", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--coverage", type=float, default=.95)
    parser.add_argument("--max-horizon", type=int, default=32768)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="two settings per grid in an isolated pilot folder")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be an unsigned 32-bit integer")
    if min(args.gp_shots, args.workers) < 1 or not 0 < args.coverage < 1 or not 256 <= args.max_horizon < 2**31:
        parser.error("Invalid budget, coverage, workers or horizon")
    if args.pilot:
        args.output_dir /= "pilot"
    names = NAMES if args.study == "both" else (args.study,)
    jobs = []
    for name in names:
        points = list(grid(name))
        if args.pilot:
            points = [points[3], points[-5]]
        jobs.extend((name, p) for p in points)
        print(f"{name}: {len(points)} points x {args.gp_shots} shots", flush=True)
    jobs.sort(key=lambda item: (item[1].speed, item[1].memory_multiplier, item[1].fidelity))
    print(f"{len(jobs)*args.gp_shots:,} proposals, {args.workers} workers, "
          f"seed {args.seed}, screen >= {args.coverage:g} through {args.max_horizon}, "
          f"validate >= {COVERAGE} twice through {CAP}, {args.output_dir}", flush=True)
    if args.plan:
        return
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = dict(coverage=args.coverage, cap=args.max_horizon, batch=BATCH, pool=POOL,
                      seed=args.seed, shots=args.gp_shots, validation_cap=CAP,
                      validation_coverage=COVERAGE, mode="final-v1")
        path = args.output_dir/"screening.json"
        if path.exists() and json.loads(path.read_text()) != config:
            parser.error("Incompatible screening settings. Choose a fresh --output-dir.")
        atomic_json(path, config)
        done = {n: [] for n in names}
        started = time.monotonic()
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            tasks = [pool.submit(cell, n, p, args) for n, p in jobs]
            for index, future in enumerate(as_completed(tasks), 1):
                name, row = future.result()
                done[name].append(row)
                dest = args.output_dir/name/"index.csv"
                write_csv(dest.with_suffix(".tmp"), sorted(done[name], key=lambda r: r["folder"]))
                dest.with_suffix(".tmp").replace(dest)
                left = (time.monotonic() - started) * (len(jobs) - index) / index
                print(f"{index}/{len(jobs)} {name} {row['folder']} {row['finite_observations']} usable "
                      f"finite shots, {row['excluded']} excluded, {row['invocation_seconds']:.1f}s, "
                      f"rough ETA {timedelta(seconds=round(left))}", flush=True)

        for name in names:
            export(args.output_dir, name, done[name])


if __name__ == "__main__":
    main()
