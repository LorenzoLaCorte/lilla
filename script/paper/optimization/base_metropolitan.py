"""Run the revised metropolitan fidelity sweeps and matched cutoff audit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
import json
import logging
from pathlib import Path

from src.optimization.gp_asymmetric_x_state import NO_CUTOFF, NumericalPolicy, cutoff_grid
from src.scripts.run_interplay import (
    KeyRateEvaluator, Point, Study, grid_cells, read_sweep, run_study,
    summarize_record, write_csv,
)
from src.scripts.run_metropolitan_scaling import metropolitan_scenario
from src.utils.gp_utils import get_asym_protocol_space

from script.paper import RUNS
from .plot_policy_regimes import plot

OUTPUT = RUNS / "metropolitan"
FIDELITIES = tuple(percent / 100 for percent in range(85, 100, 2))
MULTIPLIERS = (1, 4, 16, 64, 256)
AUDIT_MEMORY_SCALES = (1, 4)
SLOT_HORIZON = 2**18
LEADING_TREES = 3


class Metropolitan40kmStudy(Study):
    def reference(self, bin_ms=5):
        return metropolitan_scenario(4, revised_hardware=True)

    def evaluator(self, point, directory, nodes=5):
        reference = self.reference()
        scale = point.memory_multiplier
        scenario = replace(
            reference, nodes=nodes, fidelity=point.fidelity,
            p_gen=reference.p_gen * point.speed,
            amplitude_damping_rate=reference.amplitude_damping_rate / scale,
            pauli_mode_decay_rates=tuple(rate / scale for rate in reference.pauli_mode_decay_rates),
        )
        cutoffs = reference_cutoffs(reference.p_gen)
        return KeyRateEvaluator(
            scenario, NumericalPolicy(), directory, max_dists=self.max_dists,
            cutoffs=cutoffs, max_horizon=self.max_horizon, retry_errors=True,
            free_cutoff_bounds=(1, cutoffs[-1]),
        )


def reference_cutoffs(p_gen):
    # Retain the same bounds relative to the mean heralding wait.
    return cutoff_grid(round(0.5 / p_gen), round(32 / p_gen), 9)


def best_score(rows):
    return max((row for row in rows if row["status"] == "complete"),
               key=lambda row: row["key_rate_bps"], default=None)


def refine_cutoffs(tree, run, evaluate, sampled_cutoffs):
    """Scan the reference grid, then bisect intervals around the best score."""
    lower, upper = run.free_cutoff_bounds
    trials = {cutoff: evaluate(tree, cutoff)
              for cutoff in sorted({lower, *run.cutoffs, *sampled_cutoffs, upper})}
    for _ in range(4):
        best = best_score(trials.values())
        if best is None:
            break
        threshold = int(best["cutoff_bins"])
        tested = sorted(trials)
        idx = tested.index(threshold)
        neighbors = tested[max(0, idx - 1):idx] + tested[idx + 1:idx + 2]
        midpoints = {(threshold + other) // 2 for other in neighbors} - trials.keys()
        if not midpoints:
            break
        for cutoff in sorted(midpoints):
            trials[cutoff] = evaluate(tree, cutoff)
    return list(trials.values())


def audit_point(job):
    study, point, sampled = job
    # Keep the audit checkpoint separate from BO's proposal history.
    directory = study.checkpoints / "audit"
    directory /= f"F{point.fidelity}-memory{point.memory_multiplier:g}"
    run = study.evaluator(point, directory)
    tested = {}

    def evaluate(tree, cutoff):
        key = tree, cutoff
        if key not in tested:
            name = "distill_search" if any(step.startswith("d") for step in tree) else "swap"
            tested[key] = summarize_record(study, point, run.evaluate(tree, cutoff), name)
        return tested[key]

    def protocol(row):
        return tuple(json.loads(row["protocol"]))

    try:
        no_cutoff = [evaluate(tree, None) for tree in get_asym_protocol_space(study.reference().nodes, 1)]
        converged = sorted((row for row in no_cutoff if row["status"] == "complete"),
                           key=lambda row: row["key_rate_bps"], reverse=True)
        baseline = converged[0] if converged else None
        sampled_finite = [row for row in sampled if row["cutoff_bins"] != "none"]
        top_sampled = sorted((row for row in sampled_finite if row["status"] == "complete"),
                             key=lambda row: row["key_rate_bps"], reverse=True)
        shortlist = tuple(dict.fromkeys(protocol(row) for row in top_sampled))[:LEADING_TREES]
        leading = dict.fromkeys((*map(protocol, converged[:LEADING_TREES]), *shortlist))

        refined = []
        for tree in leading:
            seeds = {int(row["cutoff_bins"]) for row in top_sampled
                     if protocol(row) == tree and int(row["cutoff_bins"]) > 0}
            refined.extend(refine_cutoffs(tree, run, evaluate, seeds))

        comparison = dict(
            fidelity_in=point.fidelity, memory_multiplier=point.memory_multiplier,
            no_cutoff_candidates=len(no_cutoff), no_cutoff_converged=len(converged),
            refined_finite_candidates=len(refined),
            refined_finite_converged=sum(row["status"] == "complete" for row in refined),
            sampled_finite_candidates=len(sampled_finite),
            sampled_finite_converged=len(top_sampled),
        )
        if baseline is not None:
            comparison.update(best_no_cutoff_tree=baseline["protocol"],
                              best_no_cutoff_skr_bps=baseline["key_rate_bps"])
            same_tree = [row for row in (*top_sampled, *refined)
                         if row["protocol"] == baseline["protocol"]]
        else:
            same_tree = []
        for prefix, row in (
            ("matched_finite", best_score(same_tree)),
            ("best_finite", best_score((*top_sampled, *refined))),
        ):
            if row is None:
                continue
            rate = row["key_rate_bps"]
            slots = int(row["cutoff_bins"])
            comparison.update({
                f"{prefix}_tree": row["protocol"],
                f"{prefix}_cutoff_bins": slots,
                f"{prefix}_cutoff_seconds": slots * run.scenario.bin_seconds,
                f"{prefix}_skr_bps": rate,
            })
            if baseline is not None:
                base_rate = baseline["key_rate_bps"]
                comparison[f"{prefix}_gain_bps"] = rate - base_rate
                comparison[f"{prefix}_gain_pct"] = 100 * (rate - base_rate) / base_rate if base_rate > 0 else None

        print(f"Cutoff audit F={point.fidelity:.2f}, {point.memory_multiplier:g}×: "
              f"{len(converged)}/{len(no_cutoff)} no-cutoff trees converged", flush=True)
        return list(tested.values()), comparison
    finally:
        run.input_distribution.cache_clear()


def run_cutoff_audit(study, output, workers):
    cells = grid_cells(study, read_sweep(output / "memory/sweep.csv", study))
    jobs = [(study, Point(fidelity, 1, memory_multiplier=scale), cells[fidelity, scale])
            for scale, fidelity in product(AUDIT_MEMORY_SCALES, FIDELITIES)]
    rows, comparisons = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for candidates, comparison in pool.map(audit_point, jobs):
            rows.extend(candidates)
            comparisons.append(comparison)
            write_csv(output / "matched-cutoff-candidates.csv", rows)
            write_csv(output / "matched-cutoff-audit.csv", comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--gp-shots", type=int, default=300,
                        help="total Bayesian proposals per hardware point, including saved proposals")
    parser.add_argument("--max-horizon", type=int, default=SLOT_HORIZON)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="show configuration without running evaluations")
    mode.add_argument("--audit-only", action="store_true", help="run the audit using an existing revised sweep")
    args = parser.parse_args()
    if args.gp_shots < 1:
        parser.error("gp-shots must be positive")
    if args.workers < 1 or not 2 <= args.max_horizon < NO_CUTOFF:
        parser.error("require at least one worker and a valid horizon cap")
    logging.getLogger().setLevel(logging.ERROR)

    output = args.output_dir.resolve()
    study = Metropolitan40kmStudy(
        hardware="metropolitan", checkpoints=output / "checkpoints",
        search="bayesian", objective="skr", shots=args.gp_shots, max_dists=1,
        max_horizon=args.max_horizon,
    )
    reference = study.reference()
    params = reference.parameters()
    cutoffs = reference_cutoffs(reference.p_gen)
    dt = reference.bin_seconds
    print(f"{reference.nodes - 1} spans of 10 km; p_gen={reference.p_gen:.10f}; "
          f"slot={dt:g} s; signalling/span={params['span_signal_seconds']:g} s; "
          f"mean heralding wait={dt / reference.p_gen:.8f} s; p_swap={reference.p_swap:g}; "
          f"Bell-label accuracy={params['swap_bell_fidelity']:g}", flush=True)
    print(f"{len(FIDELITIES)} fidelities × {len(MULTIPLIERS)} multipliers per axis; "
          f"{study.shots} Bayesian proposals per point", flush=True)
    print(f"Finite-cutoff search and audit: 1–{cutoffs[-1]} bins "
          f"({dt:g}–{cutoffs[-1] * dt:g} s), plus zero and no-cutoff evaluations "
          "from the Bayesian sweep", flush=True)
    print(f"Reference cutoff grid: {cutoffs[0]}–{cutoffs[-1]} bins "
          f"({cutoffs[0] * dt:g}–{cutoffs[-1] * dt:g} s)", flush=True)
    print(f"Output: {output}", flush=True)
    if args.plan:
        return

    memory = replace(study, axis="memory")
    if not args.audit_only:
        run_study(memory, output / "memory", FIDELITIES, MULTIPLIERS, args.workers, main_grid_only=True)
        run_study(study, output, FIDELITIES, MULTIPLIERS, args.workers, main_grid_only=True)
    if not (output / "memory/sweep.csv").is_file() or not (output / "sweep.csv").is_file():
        parser.error("the audit requires both saved sweeps in the selected output directory")
    run_cutoff_audit(memory, output, args.workers)
    plot(output / "paired-sweep.pdf", output, "metropolitan", "skr",
         cutoff_audit=output / "matched-cutoff-candidates.csv")


if __name__ == "__main__":
    main()
