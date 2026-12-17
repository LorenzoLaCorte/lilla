"""Freeze each trapped-ion grid winner and vary the accepted Bell outcomes at B, C and D."""

import argparse
import fcntl
import itertools
import json
import logging
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

from src.core.pauli_adc.state import RealXState
from src.optimization.gp_asymmetric_x_state import NO_CUTOFF, NumericalPolicy, atomic_json
from src.scripts.gp_trapped_ion import IonRepeater, LiuSinglePhotonScenario, liu_single_photon_reference
from src.scripts.run_interplay import LiuSinglePhotonEvaluator, Study, grid_cells, read_sweep, select_winner, write_csv

from script.paper import DATA, RUNS
from script.paper.optimization.base_ion import ALPHAS, MULTIPLIERS

ALL = "all_corrected"
SCHEDULES = tuple(itertools.product((ALL, "phi_pair", "psi_pair"), repeat=3))
METRIC = "negativity_per_second"
OUTPUT = RUNS / "ion-fixed-postselection"


@dataclass(frozen=True)
class ScheduledSource(LiuSinglePhotonScenario):
    schedule: tuple = (ALL, ALL, ALL)

    def parameters(self):
        return dict(super().parameters(), swap_schedule_bcd=list(self.schedule))


class ScheduledRepeater(IonRepeater):
    def asymmetric_heterogeneous_protocol(self, parameters, number_of_segments):
        # Each subchain has its own locally numbered protocol. Only swaps consume labels.
        schedule = parameters["swap_schedule_bcd"]
        start = parameters["segment_start"]
        outcomes = [schedule[start + int(step[1:])] for step in parameters["protocol"]
                    if step.startswith("s")]
        return super().asymmetric_heterogeneous_protocol(
            dict(parameters, pending_outcomes=iter(outcomes)), number_of_segments)

    def compute_unit(self, parameters, pmf1, sf1, pmf2=None, sf2=None,
                     unit_kind="swap", step_size=1, t_c=1):
        if unit_kind == "swap":
            parameters = dict(parameters, bell_outcomes=next(parameters["pending_outcomes"]))
        return super().compute_unit(parameters, pmf1, sf1, pmf2, sf2, unit_kind, step_size, t_c)


class ScheduledEvaluator(LiuSinglePhotonEvaluator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.simulator = ScheduledRepeater(state_type=RealXState, efficient=True, use_fft=True,
                                           classical_communication=True)

    def _segment_input(self, start, spans, protocol, cutoff, horizon):
        return self.input_distribution(spans, protocol, cutoff, horizon, start)

    def _input_distribution(self, spans, protocol, cutoff, horizon, start):
        params = dict(self.parameters, segment_start=start, protocol=protocol, mt_cut=cutoff,
                      t_trunc=horizon)
        for key in ("p_gen", "real_x_coordinates"):
            params[key] = params[key][start:start + spans]
        for key in ("amplitude_damping_rate", "pauli_mode_decay_rates"):
            params[key] = params[key][start:start + spans + 1]
        return self.simulator.asymmetric_heterogeneous_protocol(params, spans)

    def evaluate_metrics(self, params):
        # The terminal renewal is evaluated analytically outside compute_unit.
        last = params["protocol"][-1]
        if last.startswith("s"):
            params = dict(params, bell_outcomes=self.scenario.schedule[int(last[1:])])
        return super().evaluate_metrics(params)


def fixed_points():
    directory = DATA / "optimization/search-300/ion"
    points = {}
    for axis, folder in (("memory", directory / "memory"), ("rate", directory)):
        study = Study("trapped-ion", directory, axis=axis, objective="negativity", search="bayesian")
        rows = read_sweep(folder / "sweep.csv", study) + read_sweep(folder / "followup.csv", study)
        for (fidelity, multiplier), cell in grid_cells(study, rows).items():
            best = select_winner(cell, METRIC, prefer_no_cutoff=False)
            alpha = round(1 - fidelity, 12)
            memory = int(multiplier) if axis == "memory" else 1
            speed = int(multiplier) if axis == "rate" else 1
            key = (alpha, memory, speed)
            point = dict(alpha=alpha, memory_multiplier=memory, speed=speed, fidelity_in=fidelity,
                         protocol=best["protocol"], cutoff_bins=best["cutoff_bins"],
                         reference_score=best[METRIC], reference_wait=float(best["mean_seconds"]))
            if points.setdefault(key, point) != point:
                raise ValueError(f"Different reference winners at shared point {key}")
    expected = {(alpha, m, s) for alpha in ALPHAS for m in MULTIPLIERS for s in MULTIPLIERS
                if m == 1 or s == 1}
    if set(points) != expected:
        raise ValueError("Incomplete trapped-ion reference grid")
    return list(points.values())


def run_point(job):
    point, output, horizon, schedules = job
    logging.disable(logging.INFO)
    logging.getLogger().setLevel(logging.ERROR)
    alpha, memory, speed = point["alpha"], point["memory_multiplier"], point["speed"]
    directory = output / "checkpoints" / f"alpha-{alpha:g}-memory-{memory}-rate-{speed}"
    base = liu_single_photon_reference(0.005)
    source = replace(base, fidelity=point["fidelity_in"], p_gen=base.p_gen * speed,
                     amplitude_damping_rate=base.amplitude_damping_rate / memory,
                     pauli_mode_decay_rates=tuple(rate / memory for rate in base.pauli_mode_decay_rates))
    tree = tuple(json.loads(point["protocol"]))
    cutoff = point["cutoff_bins"]
    if cutoff == "none":
        cutoff = None
    elif "/" in cutoff:
        cutoff = tuple(map(int, cutoff.split("/")))
    else:
        cutoff = int(cutoff)
    rows = []
    for schedule in schedules:
        scenario = ScheduledSource(**vars(source), schedule=schedule)
        evaluator = ScheduledEvaluator(scenario, NumericalPolicy(), directory / "-".join(schedule),
                                       max_dists=1, cutoffs=(0,), max_horizon=horizon, retry_errors=True)
        try:
            record = evaluator.evaluate(tree, cutoff)
        finally:
            evaluator.input_distribution.cache_clear()
        row = dict(**point, B=schedule[0], C=schedule[1], D=schedule[2], status=record["status"],
                   horizon=record.get("horizon"), error=record.get("error"))
        if row["status"] == "complete":
            metrics = record["metrics"]
            row.update(mean_seconds=metrics["mean_time"] * base.bin_seconds, **{
                key: metrics[key] for key in (METRIC, "negativity", "fidelity", "key_rate_bps", "e_x", "e_z")
            })
        if schedule == SCHEDULES[0]:
            if row["status"] != "complete" or not all(
                math.isclose(row[key], point[ref], rel_tol=1e-7, abs_tol=1e-14)
                for key, ref in ((METRIC, "reference_score"), ("mean_seconds", "reference_wait"))
            ):
                raise ValueError(f"All-outcome baseline failed at {directory}: {row}")
        rows.append(row)
    complete = [row for row in rows if row["status"] == "complete"]
    best = max(complete, key=lambda r: r[METRIC])
    baseline = rows[0][METRIC]
    gain = best[METRIC] - baseline
    result = dict(**best, tested=len(rows), converged=len(complete), absolute_gain=gain,
                  gain_percent=100 * gain / baseline if baseline > 0 else None,
                  zero_baseline=baseline == 0, activated=baseline == 0 and gain > 0)
    print(f"alpha={alpha:g}, memory={memory}, generation={speed}: "
          f"{len(complete)}/{len(rows)} converged, {baseline:.6g} -> {best[METRIC]:.6g}", flush=True)
    return rows, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--max-horizon", type=int, default=2**20)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--check-baselines", action="store_true", help="replay only the all-corrected schedules")
    args = parser.parse_args()
    if args.workers < 1 or not 2**19 <= args.max_horizon < NO_CUTOFF:
        parser.error("use positive workers and a horizon of at least 524288 bins for the saved winners")
    points = fixed_points()
    schedules = SCHEDULES[:1] if args.check_baselines else SCHEDULES
    print(f"{len(points)} hardware points x {len(schedules)} schedules = {len(points)*len(schedules)} "
          f"evaluations on {args.workers} workers. Output: {args.output_dir}", flush=True)
    if args.plan:
        return
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"another run is using {output}")
        jobs = [(point, output, args.max_horizon, schedules) for point in points]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(run_point, jobs))
        rows = [row for group, _ in results for row in group]
        if args.check_baselines:
            write_csv(output / "baselines.csv", rows)
            return
        winners = [best for _, best in results]
        write_csv(output / "schedules.csv", rows)
        write_csv(output / "winners.csv", winners)
        summary = dict(points=len(points), schedules=len(rows), max_horizon=args.max_horizon,
                       converged=sum(r["converged"] for r in winners),
                       improved=sum(r["absolute_gain"] > 0 for r in winners),
                       activated=sum(r["activated"] for r in winners))
        atomic_json(output / "summary.json", summary)
        print(summary)


if __name__ == "__main__":
    main()
