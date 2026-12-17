"""Compare Bell-outcome schedules at the five measured Liu Fig. 3(b) operating points."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import fcntl
from itertools import product
import json
import logging
from pathlib import Path

from src.optimization.gp_asymmetric_x_state import NO_CUTOFF, NumericalPolicy, atomic_json
from src.scripts.gp_trapped_ion import liu_single_photon_reference
from src.scripts.run_interplay import write_csv
from src.utils.gp_utils import get_asym_protocol_space

from script.paper import RUNS
from script.paper.postselection.schedules import ALL, METRIC, SCHEDULES, ScheduledEvaluator, ScheduledSource

OUTPUT = RUNS / "ion-measured-postselection"
# Alpha, heralds/s per 10-km link, equal-weight fresh Bell fidelity from Fig. 3(b).
OPERATING_POINTS = (
    (0.015, 0.196, 0.9309),
    (0.025, 0.327, 0.9301),
    (0.050, 0.654, 0.9119),
    (0.100, 1.309, 0.8511),
    (0.170, 2.226, 0.7965),
)
# Common scalar readiness cutoffs, including equality of readiness times and
# unrestricted waiting. These are in 5-ms slots.
CUTOFFS = (None, 0, 3, 6, 9, 13, 16, 20, 27, 40, 65, 100, 160, 200)


@dataclass(frozen=True)
class MeasuredSource(ScheduledSource):
    measured_fidelity: float = 0.9301

    def parameters(self):
        params = super().parameters()
        # Fit v rho_Liu(alpha) + (1-v) I/4 to the measured fresh fidelity.
        # In real-X coordinates the identity changes only the normalization.
        visibility = (self.measured_fidelity - 0.25) / (self.fidelity - 0.25)
        params["real_x_coordinates"] = [
            [state[0], *(visibility * value for value in state[1:])]
            for state in params["real_x_coordinates"]
        ]
        return dict(params, measured_fidelity=self.measured_fidelity, source_visibility=visibility)


def measured_source(point, schedule):
    alpha, rate, measured_fidelity = point
    reference = liu_single_photon_reference(0.005)
    parameters = dict(vars(reference), fidelity=1 - alpha, p_gen=rate * reference.bin_seconds)
    return MeasuredSource(**parameters, measured_fidelity=measured_fidelity, schedule=schedule)


def evaluate_schedule(job, *, max_dists=0, progress_every=0, evaluator_class=ScheduledEvaluator):
    point, schedule, trees, cutoffs, output, horizon = job
    logging.disable(logging.WARNING)
    alpha, rate, measured_fidelity = point
    scenario = measured_source(point, schedule)
    checkpoint = output / "checkpoints" / f"alpha-{alpha:g}" / "-".join(schedule)
    evaluator = evaluator_class(
        scenario, NumericalPolicy(), checkpoint, max_dists=max_dists,
        cutoffs=tuple(c for c in cutoffs if c is not None) or (0,),
        max_horizon=horizon, retry_errors=True,
    )
    rows = []
    try:
        for index, (cutoff, tree) in enumerate(product(cutoffs, trees), 1):
            record = evaluator.evaluate(tree, cutoff)
            row = dict(alpha=alpha, herald_rate=rate, p_gen=scenario.p_gen, measured_fidelity=measured_fidelity,
                       B=schedule[0], C=schedule[1], D=schedule[2], tree=json.dumps(tree),
                       cutoff_bins=cutoff, cutoff_ms=None if cutoff is None else 5 * cutoff,
                       status=record["status"], horizon=record.get("horizon"), error=record.get("error"))
            if record["status"] == "complete":
                metrics = record["metrics"]
                mean_seconds = metrics["mean_time"] * scenario.bin_seconds
                row.update(mean_seconds=mean_seconds, delivery_rate_per_second=1 / mean_seconds, **{
                    key: metrics[key] for key in (METRIC, "negativity", "fidelity", "key_rate_bps", "e_x", "e_z")
                })
            rows.append(row)
            if progress_every and index % progress_every == 0:
                print(f"{'/'.join(schedule)}: {index:,}/{len(cutoffs) * len(trees):,} checked", flush=True)
    finally:
        evaluator.input_distribution.cache_clear()
    return rows


def summarize_point(point, rows):
    summary = dict(alpha=point[0], herald_rate=point[1], measured_fidelity=point[2])
    for name, postselected in (("all_outcomes", False), ("postselected", True)):
        group = [row for row in rows if any(row[site] != ALL for site in "BCD") == postselected]
        counts = Counter(row["status"] for row in group)
        best = max((row for row in group if row["status"] == "complete"),
                   key=lambda row: row[METRIC], default=None)
        summary[f"{name}_tested"] = len(group)
        summary[f"{name}_converged"] = counts["complete"]
        summary[f"{name}_status_counts"] = dict(counts)
        summary[f"{name}_best"] = best
    baseline, selected = summary["all_outcomes_best"], summary["postselected_best"]
    if baseline is not None and selected is not None:
        gain = selected[METRIC] - baseline[METRIC]
        summary.update(absolute_gain=gain,
                       gain_percent=100 * gain / baseline[METRIC] if baseline[METRIC] > 0 else None,
                       activated=baseline[METRIC] == 0 and gain > 0)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--max-horizon", type=int, default=2**18)
    parser.add_argument("--alpha", type=float, choices=[point[0] for point in OPERATING_POINTS],
                        help="run just one excitation probability, expressed as a fraction")
    parser.add_argument("--plan", action="store_true", help="show the hardware and search size without evaluating")
    args = parser.parse_args()
    if args.workers < 1 or not 2 <= args.max_horizon < NO_CUTOFF:
        parser.error("require positive workers and a valid horizon")
    points = [point for point in OPERATING_POINTS if args.alpha is None or point[0] == args.alpha]
    trees = get_asym_protocol_space(5, 0)
    jobs = [(point, schedule, trees, CUTOFFS, args.output_dir, args.max_horizon)
            for point, schedule in product(points, SCHEDULES)]
    for point in points:
        scenario = measured_source(point, SCHEDULES[0])
        print(f"alpha={100 * point[0]:g}%  R={point[1]:g}/s  p_gen={scenario.p_gen:g}  F0={point[2]:g}")
    print(f"{len(jobs) * len(trees) * len(CUTOFFS):,} evaluations on {args.workers} workers "
          f"in {args.output_dir}", flush=True)
    if args.plan:
        return
    output = args.output_dir
    export = output if args.alpha is None else output / f"alpha-{args.alpha:g}"
    export.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"another run is using {output}")
        atomic_json(export / "experiment.json", dict(
            source="Liu et al., Fig. 3(b), DOI 10.1038/s41586-026-10177-4",
            fresh_state="visibility * Liu(alpha) + (1 - visibility) * I/4",
            cutoff_bins=CUTOFFS, dt_seconds=0.005, max_horizon=args.max_horizon,
            hardware=[measured_source(point, SCHEDULES[0]).parameters() for point in points],
        ))
        per_point = {point[0]: [] for point in points}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(evaluate_schedule, job) for job in jobs]
            for index, future in enumerate(as_completed(futures), 1):
                rows = future.result()
                per_point[rows[0]["alpha"]].extend(rows)
                if index % 5 == 0 or index == len(jobs):
                    print(f"{index}/{len(jobs)} schedule jobs finished", flush=True)
        rows = [row for point in points for row in per_point[point[0]]]
        rows.sort(key=lambda r: (r["alpha"], r["B"], r["C"], r["D"], r["tree"],
                                 -1 if r["cutoff_bins"] is None else r["cutoff_bins"]))
        write_csv(export / "schedules.csv", rows)
        summaries = [summarize_point(point, [row for row in rows if row["alpha"] == point[0]]) for point in points]
        atomic_json(export / "summary.json", summaries)
        print(f"Results written to {export}", flush=True)
        for summary in summaries:
            baseline, selected = summary["all_outcomes_best"], summary["postselected_best"]
            baseline_rate = "unresolved" if baseline is None else f"{baseline[METRIC]:.6g}"
            selected_rate = "unresolved" if selected is None else f"{selected[METRIC]:.6g}"
            print(f"alpha={100 * summary['alpha']:g}%  all outcomes {baseline_rate}  "
                  f"postselected {selected_rate} negativity/s", flush=True)


if __name__ == "__main__":
    main()
