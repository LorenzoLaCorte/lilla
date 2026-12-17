"""Compare BBM92 rates for the optimistic chain with one faulty span or node."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import fcntl
from functools import lru_cache
import json
import logging
from pathlib import Path

import numpy as np

from src.core.pauli_adc.swap_join_sequential_efficient import real_x_attempt_join_sequential_efficient
from src.optimization.gp_asymmetric_x_state import (
    JointEvaluator, NO_CUTOFF, NumericalPolicy, atomic_json, pooled_metrics,
)
from src.scripts.gp_trapped_ion_negativity import negativity
from src.scripts.run_interplay import SWAP, SlotScenario, write_csv
from src.scripts.run_metropolitan_scaling import metropolitan_scenario
from src.utils.gp_utils import get_asym_protocol_space, get_asym_protocol_space_size

from script.paper import RUNS


SPANS = 4
OUTPUT = RUNS / "heterogeneity"


@dataclass(frozen=True)
class FaultScenario(SlotScenario):
    last_link_fidelity: float | None = None

    def parameters(self):
        parameters = super().parameters()
        if self.last_link_fidelity is not None:
            fidelity = self.last_link_fidelity
            parameters["lambdas"][-1] = [fidelity, *((1 - fidelity) / 3,) * 3]
        return parameters


def scenarios():
    reference = FaultScenario(**vars(metropolitan_scenario(SPANS, revised_hardware=True)))
    probabilities = (reference.p_gen,) * SPANS
    relaxation = reference.amplitude_damping_rate
    pauli = reference.pauli_mode_decay_rates
    return {
        "healthy": reference,
        "slow-link": replace(reference, p_gen=(*probabilities[:-1], probabilities[-1] / 10)),
        "low-fidelity-link": replace(reference, last_link_fidelity=0.9 * reference.fidelity),
        "short-lived-memory": replace(
            reference, amplitude_damping_rate=(relaxation,) * SPANS + (10 * relaxation,),
            pauli_mode_decay_rates=(pauli,) * SPANS + (tuple(10 * rate for rate in pauli),),
        ),
    }


class FaultEvaluator(JointEvaluator):
    score_field = "key_rate_bps"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_distribution = lru_cache(maxsize=12)(self._input_distribution)

    def _input_distribution(self, start, stop, protocol, horizon):
        params = dict(self.parameters, protocol=protocol, mt_cut=NO_CUTOFF, t_trunc=horizon)
        for key in ("p_gen", "lambdas"):
            params[key] = params[key][start:stop]
        for key in ("pauli_mode_decay_rates", "amplitude_damping_rate"):
            params[key] = params[key][start:stop + 1]
        return self.simulator.asymmetric_heterogeneous_protocol(params, stop - start)

    def evaluate_metrics(self, params):
        """Truncate the final operation's inputs and sum its full renewal."""
        *prefix, final = params["protocol"]
        horizon = params["t_trunc"]
        spans = self.scenario.nodes - 1
        if final.startswith("s"):
            split = int(final[1:]) + 1
            left = tuple(step for step in prefix if int(step[1:]) < split)
            right = tuple(step[0] + str(int(step[1:]) - split)
                          for step in prefix if int(step[1:]) >= split)
            pmf1, states1 = self.input_distribution(0, split, left, horizon)
            pmf2, states2 = self.input_distribution(split, spans, right, horizon)
            nodes = [0, split, spans]
            operation, success_key, delay = "swap", "p_swap", max(split, spans - split)
        else:
            pmf1, states1 = self.input_distribution(0, spans, tuple(prefix), horizon)
            pmf2, states2 = pmf1, states1
            nodes = [0, spans]
            operation, success_key, delay = "dist", "p_distillation", spans

        coverage = float(pmf1.sum() * pmf2.sum())
        missing = dict(coverage=coverage, mean_time=None, key_rate=None, negativity_per_second=None)
        if coverage < self.policy.coverage:
            return missing
        # The optimistic model uses one simulation bin of signalling per span.
        attempt = real_x_attempt_join_sequential_efficient(
            pmf1, pmf2, states1, states2, operation=operation, cutoff=NO_CUTOFF,
            hardware_success=params[success_key], bell_outcomes=params["bell_outcomes"],
            distillation_strategy=params["distillation_strategy"], communication_time=delay,
            node_pauli_rates=[params["pauli_mode_decay_rates"][node] for node in nodes],
            node_adc_rates=[params["amplitude_damping_rate"][node] for node in nodes],
        )
        success = float(attempt.valid_success.sum())
        if success <= 0:
            return missing
        duration = np.dot(np.arange(horizon) + delay, attempt.valid_success + attempt.valid_failure)
        mean = float(duration / success)
        average = attempt.weighted_success.sum(axis=0) / success
        metrics = pooled_metrics(average, mean, coverage)
        metrics["negativity"] = negativity(average)
        metrics["negativity_per_second"] = metrics["negativity"] / (mean * params["bin_seconds"])
        metrics["key_rate_bps"] = metrics["key_rate"] / params["bin_seconds"]
        return metrics


def evaluate_protocols(job):
    name, scenario, protocols, output, beta, max_horizon = job
    logging.getLogger("src.optimization.gp_asymmetric_x_state").setLevel(logging.WARNING)
    checkpoint = output / name
    checkpoint.mkdir(parents=True, exist_ok=True)
    # Workers share metadata. Each worker owns a disjoint set of evaluation files.
    with (checkpoint / ".initialize.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run = FaultEvaluator(
            scenario, NumericalPolicy(), checkpoint, max_dists=beta,
            cutoffs=(0,), max_horizon=max_horizon, retry_errors=True,
        )
    rows = {}
    try:
        for index, tree in enumerate(protocols, 1):
            record = run.evaluate(tree, None)
            row = dict(case=name, protocol=json.dumps(tree), status=record["status"],
                       horizon=record.get("horizon"), error=record.get("error"))
            if record["status"] == "complete":
                metrics = record["metrics"]
                row.update(skr_bps=record["key_rate_bps"],
                           mean_delivery_seconds=metrics["mean_time"] * scenario.bin_seconds,
                           secret_fraction=metrics["secret_fraction"], fidelity=metrics["fidelity"],
                           e_x=metrics["e_x"], e_z=metrics["e_z"])
            rows[tree] = row
            if index % 100 == 0 or index == len(protocols):
                print(f"{name}: worker checked {index:,}/{len(protocols):,} protocols", flush=True)
    finally:
        run.input_distribution.cache_clear()
    return name, rows


def summarize_case(name, rows, beta, output):
    completed = {tree: row for tree, row in rows.items() if row["status"] == "complete"}
    best = max(completed, key=lambda tree: completed[tree]["skr_bps"], default=None)
    swaps = (tree for tree in completed if len(tree) == SPANS - 1)
    best_swaps = max(swaps, key=lambda tree: completed[tree]["skr_bps"], default=None)
    summary = dict(case=name, beta=beta, protocol_space=len(rows), converged=len(completed),
                   all_protocols_converged=len(completed) == len(rows))
    if best is not None:
        summary.update(completed[best])
    write_csv(output / name / "candidates.csv", list(rows.values()))
    return rows, summary, best, best_swaps


def run_study(cases, output, beta, max_horizon, workers):
    atomic_json(output / "experiment.json", dict(
        beta=beta, cutoff=None, max_input_horizon_bins=max_horizon,
        scenario_parameters={name: scenario.parameters() for name, scenario in cases.items()},
    ))
    protocols = get_asym_protocol_space(SPANS + 1, beta)
    workers = min(workers, len(protocols))
    rows_by_case = {name: {} for name in cases}
    # Start the slow-link case first. Striding distributes trees of different
    # sizes across workers while keeping each protocol in exactly one job.
    order = ("slow-link", "healthy", "low-fidelity-link", "short-lived-memory")
    jobs = [(name, cases[name], protocols[index::workers], output, beta, max_horizon)
            for name in order for index in range(workers)]
    if workers == 1:
        for job in jobs:
            name, rows = evaluate_protocols(job)
            rows_by_case[name].update(rows)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for name, rows in pool.map(evaluate_protocols, jobs):
                rows_by_case[name].update(rows)

    # Use the enumeration order for exports and tie-breaking at any worker count.
    results = {
        name: summarize_case(name, {tree: rows[tree] for tree in protocols}, beta, output)
        for name, rows in rows_by_case.items()
    }
    comparisons = {"balanced-swap-only": SWAP}
    for name, (_, _, best, best_swaps) in results.items():
        if best is not None:
            comparisons[f"best-{name}"] = best
        if best_swaps is not None:
            comparisons[f"best-swap-only-{name}"] = best_swaps
    write_csv(output / "candidates.csv", [row for rows, _, _, _ in results.values() for row in rows.values()])
    write_csv(output / "winners.csv", [summary for _, summary, _, _ in results.values()])
    write_csv(output / "matched-protocols.csv", [
        dict(selection=label, **rows[tree])
        for label, tree in comparisons.items()
        for rows, _, _, _ in results.values()
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beta", type=int, choices=(0, 1, 2), default=2,
                        help="maximum DEJMPS rounds per tree vertex")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=1,
                        help="number of processes evaluating protocols")
    parser.add_argument("--max-horizon", type=int, default=2**18, help="input horizon cap in slots")
    parser.add_argument("--plan", action="store_true", help="print the study design and exit")
    args = parser.parse_args()
    if not 2 <= args.max_horizon < NO_CUTOFF:
        parser.error("max-horizon must be at least two slots and below the no-cutoff sentinel")
    if args.workers < 1:
        parser.error("workers must be positive")
    logging.getLogger().setLevel(logging.WARNING)

    cases = scenarios()
    output = args.output_dir / f"beta-{args.beta}"
    size = get_asym_protocol_space_size(SPANS + 1, args.beta)
    print(f"40 km, four 10-km spans, no cutoff: {size:,} trees per case, β={args.beta}", flush=True)
    print(f"50 µs slots, deterministic swaps, p_gen={cases['healthy'].p_gen:.10f} per healthy span")
    print("Healthy: F0=0.970, T1=2.40 s, T2=1.71 s")
    print("Faults: p_gen / 10 or F0=0.873 on span DE, or T1=0.240 s and T2=0.171 s at node E")
    print(f"{min(args.workers, size)} workers writing to {output}", flush=True)
    if args.plan:
        return

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"another study is already using {output}")
        run_study(cases, output, args.beta, args.max_horizon, args.workers)


if __name__ == "__main__":
    main()
