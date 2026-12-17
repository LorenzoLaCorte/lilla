"""Stage A: all Bell acceptance schedules on the balanced Figure 6 tree."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import fcntl
from pathlib import Path

from src.optimization.gp_asymmetric_x_state import NO_CUTOFF, NumericalPolicy, atomic_json
from src.scripts.run_interplay import write_csv
from script.paper import RUNS
from script.paper.postselection.measured import OPERATING_POINTS, evaluate_schedule, measured_source, summarize_point
from script.paper.postselection.schedules import METRIC, SCHEDULES

TREE = ("s0", "s2", "s1")
POINT = next(point for point in OPERATING_POINTS if point[0] == 0.10)
CUTOFFS = (*range(3, 12), None)
OUTPUT = RUNS / "ion-stage-a"


def run(output, workers, horizon):
    atomic_json(output / "experiment.json", dict(
        alpha=POINT[0], herald_rate=POINT[1], measured_fidelity=POINT[2],
        hardware=measured_source(POINT, SCHEDULES[0]).parameters(),
        tree=TREE, schedules_bcd=SCHEDULES, cutoff_bins=CUTOFFS,
        max_horizon=horizon, convergence=asdict(NumericalPolicy()), objective=METRIC,
    ))
    batches = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(evaluate_schedule, (POINT, schedule, [TREE], CUTOFFS, output, horizon)): schedule
                for schedule in SCHEDULES}
        for i, future in enumerate(as_completed(jobs), 1):
            batch = future.result()
            batches[jobs[future]] = batch
            complete = sum(r["status"] == "complete" for r in batch)
            print(f"{i}/{len(jobs)} schedules finished, {complete}/{len(batch)} converged in this batch",
                  flush=True)

    rows = [r for schedule in SCHEDULES for r in batches[schedule]]
    write_csv(output / "schedules.csv", rows)
    summary = summarize_point(POINT, rows)
    complete = sum(r["status"] == "complete" for r in rows)
    summary["fully_converged"] = complete == len(SCHEDULES) * len(CUTOFFS)
    atomic_json(output / "summary.json", summary)
    print(f"{complete}/{len(rows)} converged. Results in {output}")
    if not summary["fully_converged"]:
        raise SystemExit("Check schedules.csv for unresolved cases. Increase --max-horizon to resume limited cases.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-horizon", type=int, default=2**20,
                        help="cap on adaptive horizon doubling, in 5-ms bins")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or not 2 <= args.max_horizon < NO_CUTOFF:
        parser.error("require positive workers and a valid horizon cap")
    print(f"Balanced swap-only tree, alpha={POINT[0]:g}, {len(SCHEDULES)} schedules x "
          f"{len(CUTOFFS)} cutoffs (15–55 ms in 5-ms steps plus unrestricted), "
          f"up to {args.max_horizon:,} bins", flush=True)
    if args.plan:
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output_dir, args.workers, args.max_horizon)


if __name__ == "__main__":
    main()
