"""Stage A*: all five swap-only trees, all Bell schedules and Figure 6 or 7 cutoffs."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import fcntl
from itertools import product
import json
import logging
from pathlib import Path

from src.core.pauli_adc.state import RealXState
from src.optimization.gp_asymmetric_x_state import NO_CUTOFF, NumericalPolicy, atomic_json
from src.scripts.run_interplay import write_csv
from src.utils.gp_utils import get_asym_protocol_space
from script.paper import DATA, RUNS
from script.paper.postselection.measured import evaluate_schedule, measured_source, summarize_point
from script.paper.postselection.schedules import METRIC, SCHEDULES, ScheduledEvaluator, ScheduledRepeater
from script.paper.postselection.stage_a import CUTOFFS, POINT

OUTPUT = RUNS / "ion-stage-a-star"


def with_survival_bin(pmf, states):
    """Store P(T >= H-1) in the last bin. Only its probability may be used."""
    pmf, states = pmf.copy(), states.copy()
    tail = 1.0 - pmf[:-1].sum()
    if tail < -1e-10:
        raise ValueError("Input distribution exceeds unit probability")
    pmf[-1] = max(0.0, tail)
    states[-1] = (1, 0, 0, 0, 0, 0)
    return pmf, states


class PrefixRepeater(ScheduledRepeater):
    def compute_unit(self, parameters, pmf1, sf1, pmf2, sf2, unit_kind="swap", step_size=1, t_c=1):
        # A finite cutoff can abort early even if the partner finishes beyond H.
        # The signalling delay pushes every non-abort involving the survival
        # bin beyond the retained prefix, so its placeholder state never enters.
        if unit_kind != "swap" or t_c < 1 or parameters["span_signal_seconds"] <= 0:
            raise ValueError("Stage A* requires swaps with positive signalling delay")
        if parameters["mt_cut"] != NO_CUTOFF:
            pmf1, sf1 = with_survival_bin(pmf1, sf1)
            pmf2, sf2 = with_survival_bin(pmf2, sf2)
        return super().compute_unit(parameters, pmf1, sf1, pmf2, sf2, unit_kind, step_size, t_c)


class StageAStarEvaluator(ScheduledEvaluator):
    """For finite 1+3 swaps, integrate late partners into cutoff failures."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.simulator = PrefixRepeater(state_type=RealXState, efficient=True, use_fft=True,
                                        classical_communication=True)

    def _segment_input(self, start, spans, protocol, cutoff, horizon):
        pmf, states = super()._segment_input(start, spans, protocol, cutoff, horizon)
        if cutoff == NO_CUTOFF or spans == 2:
            return pmf, states
        if spans == 3:
            return with_survival_bin(pmf, states)
        # For elementary T <= H-2-C, every partner at H-1 or later causes
        # exactly the same abort at T+C+delay. Omit only the geometric tail
        # T > H-2-C. The parent checks coverage of the represented pairs.
        if spans != 1 or horizon <= cutoff + 2:
            raise ValueError("Expected a four-segment tree and horizon larger than C+2")
        pmf = pmf.copy()
        pmf[horizon - 1 - cutoff:] = 0
        return pmf, states

    def evaluate_metrics(self, params):
        result = super().evaluate_metrics(params)
        if params["mt_cut"] != NO_CUTOFF and params["protocol"][-1] != "s1":
            n = params["t_trunc"] - 2 - params["mt_cut"]
            tail = (1 - min(params["p_gen"])) ** n
            result["omitted_elementary_mass"] = tail
            # Independently require a negligible geometric tail, even when
            # two shorter horizons would pass the usual convergence checks.
            if tail > 1e-18:
                result["mean_time"] = None
        return result


def grid_cutoffs():
    """Union of attempted cutoffs, including unresolved proposals, in both ion panels."""
    root = DATA / "optimization/search-300/ion-calibrated"
    bins = set()
    for path in (root / "memory/sweep.csv", root / "sweep.csv"):
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if float(row["bin_ms"]) != 5:
                    raise ValueError(f"Expected 5-ms bins in {path}")
                value = row["cutoff_bins"]
                bins.add(None if value == "none" else int(value))
    if None not in bins or not set(CUTOFFS).issubset(bins):
        raise ValueError("The calibrated grid must include the Figure 6 controls")
    return (*sorted(bins - {None}), None)


def run(output, trees, workers, horizon, cutoffs=CUTOFFS):
    expected = set(product(trees, SCHEDULES, cutoffs))
    # Bound checkpoint memory and distribute the long grid evenly across workers.
    chunks = [cutoffs[i:i + 32] for i in range(0, len(cutoffs), 32)]
    jobs = []
    for i, chunk in enumerate(chunks):
        folder = output if len(chunks) == 1 else output / f"batch-{i:03d}"
        jobs.extend((POINT, schedule, trees, chunk, folder, horizon) for schedule in SCHEDULES)
    atomic_json(output / "experiment.json", dict(
        alpha=POINT[0], herald_rate=POINT[1], measured_fidelity=POINT[2],
        hardware=measured_source(POINT, SCHEDULES[0]).parameters(),
        trees=trees, schedules_bcd=SCHEDULES, cutoff_bins=cutoffs,
        max_horizon=horizon, convergence=asdict(NumericalPolicy()), objective=METRIC,
        finite_unbalanced="late partner counted as cutoff abort, elementary tail <= 1e-18",
    ))
    batches = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(evaluate_schedule, job, evaluator_class=StageAStarEvaluator): index
                   for index, job in enumerate(jobs)}
        checked = converged = 0
        for i, future in enumerate(as_completed(futures), 1):
            batch = future.result()
            batches[futures[future]] = batch
            checked += len(batch)
            converged += sum(r["status"] == "complete" for r in batch)
            print(f"{i}/{len(jobs)} batches, {checked}/{len(expected)} evaluated, "
                  f"{converged} converged", flush=True)
    rows = [r for index in range(len(jobs)) for r in batches[index]]
    keys = {(tuple(json.loads(r["tree"])), tuple(r[k] for k in "BCD"), r["cutoff_bins"]) for r in rows}
    if keys != expected or len(rows) != len(expected):
        raise RuntimeError("Incomplete or duplicate Stage A* cases")
    write_csv(output / "schedules.csv", rows)
    summary = summarize_point(POINT, rows)
    complete = sum(r["status"] == "complete" for r in rows)
    summary["fully_converged"] = complete == len(rows)
    atomic_json(output / "summary.json", summary)
    print(f"{complete}/{len(rows)} converged. Results in {output}")
    if not summary["fully_converged"]:
        raise SystemExit("Inspect schedules.csv and increase --max-horizon for limited cases.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-horizon", type=int, default=2**20)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--grid-cutoffs", action="store_true",
                        help="use all distinct cutoffs attempted in the calibrated Figure 7 panels")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or not 2**14 <= args.max_horizon < NO_CUTOFF:
        parser.error("require positive workers and a horizon cap of at least 16384 bins")
    logging.getLogger().setLevel(logging.WARNING)
    trees = get_asym_protocol_space(5, 0)
    cutoffs = grid_cutoffs() if args.grid_cutoffs else CUTOFFS
    output = args.output_dir or (RUNS / "ion-stage-a-star-grid" if args.grid_cutoffs else OUTPUT)
    print(f"{len(trees)} swap trees x {len(SCHEDULES)} schedules x {len(cutoffs)} cutoffs "
          f"= {len(trees) * len(SCHEDULES) * len(cutoffs):,} evaluations, "
          f"alpha={POINT[0]:g}, up to {args.max_horizon:,} bins", flush=True)
    if args.plan:
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(output, trees, args.workers, args.max_horizon, cutoffs)


if __name__ == "__main__":
    main()
