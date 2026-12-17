"""Exhaustively compare swap–distill trees and Bell schedules at measured 10% excitation."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from functools import partial
import logging
from pathlib import Path

from src.optimization.gp_asymmetric_x_state import NO_CUTOFF, atomic_json
from src.scripts.run_interplay import write_csv
from src.utils.gp_utils import get_asym_protocol_space

from script.paper import RUNS
from script.paper.postselection.measured import (
    CUTOFFS, OPERATING_POINTS, evaluate_schedule, measured_source, summarize_point,
)
from script.paper.postselection.schedules import METRIC, SCHEDULES

POINT = next(point for point in OPERATING_POINTS if point[0] == 0.10)
OUTPUT = RUNS / "ion-joint-postselection-alpha-010"
MAX_DISTS = 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-horizon", type=int, default=2**18,
                        help="terminal input horizon cap in 5-ms bins")
    cutoff_options = parser.add_mutually_exclusive_group()
    cutoff_options.add_argument("--no-cutoff", action="store_true",
                                help="evaluate only unrestricted waiting")
    cutoff_options.add_argument("--cutoff-bins", type=int,
                                help="evaluate only this global cutoff, in 5-ms bins")
    cutoff_options.add_argument("--max-cutoff-bins", type=int,
                        help="enumerate every global cutoff from 0 through this many bins, plus no cutoff")
    parser.add_argument("--plan", action="store_true", help="show the search size and exit")
    args = parser.parse_args()
    if args.workers < 1 or not 2 <= args.max_horizon < NO_CUTOFF:
        parser.error("require positive workers and a valid horizon")
    max_cutoff = args.max_cutoff_bins
    for cutoff in (args.cutoff_bins, max_cutoff):
        if cutoff is not None and not 0 <= cutoff < NO_CUTOFF:
            parser.error("require a nonnegative finite cutoff below the no-cutoff sentinel")

    logging.getLogger().setLevel(logging.WARNING)
    if args.no_cutoff:
        cutoffs = (None,)
        default_output = OUTPUT.with_name(f"{OUTPUT.name}-no-cutoff")
    elif args.cutoff_bins is not None:
        cutoffs = (args.cutoff_bins,)
        default_output = OUTPUT.with_name(f"{OUTPUT.name}-cutoff-{args.cutoff_bins}-bins")
    elif max_cutoff is not None:
        cutoffs = (None, *range(max_cutoff + 1))
        default_output = OUTPUT.with_name(f"{OUTPUT.name}-cutoffs-0-{max_cutoff}")
    else:
        cutoffs, default_output = CUTOFFS, OUTPUT
    output = args.output_dir or default_output
    trees = get_asym_protocol_space(5, MAX_DISTS)
    hardware = measured_source(POINT, SCHEDULES[0])
    print(f"alpha={100 * POINT[0]:g}%, R={POINT[1]:g}/s, p_gen={hardware.p_gen:g}, F0={POINT[2]:g}")
    print(f"{len(trees):,} trees x {len(SCHEDULES)} acceptance schedules x {len(cutoffs):,} cutoffs "
          f"= {len(trees) * len(SCHEDULES) * len(cutoffs):,} evaluations on {args.workers} workers")
    cutoff_description = "unrestricted waiting" if args.no_cutoff else (
        str(cutoffs) if max_cutoff is None else f"0–{max_cutoff}, unrestricted")
    print(f"Global cutoffs in bins: {cutoff_description}")
    print(f"Output: {output}", flush=True)
    if args.plan:
        return

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"another run is using {output}")
        atomic_json(output / "experiment.json", dict(
            source="Liu et al., Fig. 3(b), DOI 10.1038/s41586-026-10177-4",
            fresh_state="visibility * Liu(alpha) + (1 - visibility) * I/4",
            hardware=hardware.parameters(), span_km=10, max_distillations_per_vertex=MAX_DISTS,
            trees=len(trees), swap_schedules=SCHEDULES, cutoff_bins=cutoffs,
            max_horizon=args.max_horizon, objective=METRIC,
        ))
        jobs = [(POINT, schedule, trees, cutoffs, output, args.max_horizon)
                for schedule in SCHEDULES]
        evaluate = partial(evaluate_schedule, max_dists=MAX_DISTS, progress_every=1000)
        batches = {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(evaluate, job): schedule for job, schedule in zip(jobs, SCHEDULES)}
            for index, future in enumerate(as_completed(futures), 1):
                batches[futures[future]] = future.result()
                print(f"{index}/{len(SCHEDULES)} acceptance schedules finished", flush=True)
        rows = [row for schedule in SCHEDULES for row in batches[schedule]]
        write_csv(output / "schedules.csv", rows)
        summary = summarize_point(POINT, rows)
        summary["fully_converged"] = all(row["status"] == "complete" for row in rows)
        atomic_json(output / "summary.json", summary)
        for group in ("all_outcomes", "postselected"):
            best = summary[f"{group}_best"]
            rate = "unresolved" if best is None else f"{best[METRIC]:.6g}"
            print(f"{group}: {rate} negativity/s, "
                  f"{summary[f'{group}_converged']:,}/{summary[f'{group}_tested']:,} converged")
        print(f"Results written to {output}", flush=True)


if __name__ == "__main__":
    main()
