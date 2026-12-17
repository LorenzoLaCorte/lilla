"""Compare optimal DEJMPS placement with and without amplitude damping at fixed T2."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import logging
from pathlib import Path

from src.optimization.gp_asymmetric_x_state import NO_CUTOFF, NumericalPolicy
from src.scripts.run_interplay import write_csv
from src.scripts.run_metropolitan_scaling import (
    ProtocolEvaluator, metropolitan_scenario,
)
from src.utils.gp_utils import get_asym_protocol_space, get_asym_protocol_space_size

from script.paper import RUNS

OUTPUT = RUNS / "damping"
REFERENCES = {
    "swap-only": ("s0", "s2", "s1"),
    "elementary-only": ("d0", "d1", "s0", "d2", "d3", "s2", "s1"),
    "qcnc-beta1": ("d0", "d1", "s0", "d2", "d3", "s2", "d1", "d3", "s1"),
    "intermediate-and-final": ("s0", "s2", "d1", "d3", "s1", "d3"),
}


def memory_regimes():
    reference = metropolitan_scenario(4, revised_hardware=True)
    x, y, z = reference.pauli_mode_decay_rates
    half_relaxation = reference.amplitude_damping_rate / 2
    # Reassign the transverse contribution of relaxation to pure dephasing.
    return {
        "with-ad": reference,
        "without-ad": replace(
            reference, amplitude_damping_rate=0,
            pauli_mode_decay_rates=(x + half_relaxation, y + half_relaxation, z),
        ),
    }


def evaluate_protocols(name, scenario, output, beta, max_horizon, protocols, *, evaluator=ProtocolEvaluator):
    run = evaluator(
        scenario, NumericalPolicy(), output,
        max_dists=beta, cutoffs=(0,), max_horizon=max_horizon, retry_errors=True,
    )
    rows = {}
    try:
        for index, tree in enumerate(protocols, start=1):
            record = run.evaluate(tree, None)
            row = dict(regime=name, protocol=json.dumps(tree), status=record["status"],
                       horizon=record.get("horizon"), error=record.get("error"))
            if record["status"] == "complete":
                metrics = record["metrics"]
                row.update(skr_bps=record["key_rate_bps"],
                           mean_delivery_seconds=metrics["mean_time"] * scenario.bin_seconds,
                           secret_fraction=metrics["secret_fraction"],
                           e_x=metrics["e_x"], e_z=metrics["e_z"], fidelity=metrics["fidelity"])
            rows[tree] = row
            if index % 100 == 0 or index == len(protocols):
                print(f"{name}: checked {index}/{len(protocols)} protocols", flush=True)
    finally:
        if hasattr(run, "input_distribution"):
            run.input_distribution.cache_clear()
    return rows


def evaluate_regime(name, scenario, args, protocols):
    rows = evaluate_protocols(name, scenario, args.output_dir / name,
                              args.beta, args.max_horizon, protocols)
    completed = {tree: row for tree, row in rows.items() if row["status"] == "complete"}
    best = max(completed, key=lambda tree: completed[tree]["skr_bps"], default=None)
    relaxation_rate = scenario.amplitude_damping_rate
    transverse_rate = scenario.pauli_mode_decay_rates[0] + relaxation_rate / 2
    summary = dict(regime=name, beta=args.beta,
                   t1_seconds=scenario.bin_seconds / relaxation_rate if relaxation_rate else None,
                   t2_seconds=scenario.bin_seconds / transverse_rate,
                   protocol_space=len(protocols), converged=len(completed),
                   all_protocols_converged=len(completed) == len(protocols))
    if best is not None:
        summary.update(completed[best])
    return rows, summary, best


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beta", type=int, choices=(1, 2), default=2,
                        help="maximum DEJMPS rounds per tree vertex")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1,
                        help="run the two memory regimes serially or in separate processes")
    parser.add_argument("--max-horizon", type=int, default=2**18, help="simulation horizon cap in slots")
    parser.add_argument("--plan", action="store_true", help="show the comparison without running simulations")
    args = parser.parse_args(argv)
    if not 2 <= args.max_horizon < NO_CUTOFF:
        parser.error("max-horizon must be at least two slots and below the no-cutoff sentinel")
    logging.getLogger().setLevel(logging.WARNING)
    if args.output_dir is None:
        args.output_dir = OUTPUT if args.beta == 2 else OUTPUT.with_name("damping-beta-1")
    regimes = memory_regimes()
    nodes = regimes["with-ad"].nodes
    size = get_asym_protocol_space_size(nodes, args.beta)
    print(f"40 km, beta={args.beta}, no cutoff: {size:,} protocols per regime "
          f"({size * len(regimes):,} total), fixed T2=1.71 s, {args.workers} worker(s)", flush=True)
    for name, scenario in regimes.items():
        params = scenario.parameters()
        print(f"{name}: slot={scenario.bin_seconds:g} s, "
              f"signalling/span={params['span_signal_seconds']:g} s, "
              f"p_gen={scenario.p_gen:.10f}, p_swap={scenario.p_swap:g}, "
              f"Bell-label accuracy={params['swap_bell_fidelity']:g}", flush=True)
    print(f"Output: {args.output_dir}", flush=True)
    if args.plan:
        print("with-ad: T1 = 2.40 s")
        print("without-ad: relaxation disabled, pure dephasing adjusted to retain T2")
        return

    protocols = get_asym_protocol_space(nodes, args.beta)
    if args.workers == 1:
        results = {name: evaluate_regime(name, scenario, args, protocols)
                   for name, scenario in regimes.items()}
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {name: pool.submit(evaluate_regime, name, scenario, args, protocols)
                       for name, scenario in regimes.items()}
            results = {name: future.result() for name, future in futures.items()}
    write_csv(args.output_dir / "candidates.csv", [row for rows, _, _ in results.values() for row in rows.values()])
    write_csv(args.output_dir / "winners.csv", [summary for _, summary, _ in results.values()])
    comparisons = dict(REFERENCES)
    for name, (_, _, best) in results.items():
        if best is not None:
            comparisons[f"winner-{name}"] = best
    write_csv(args.output_dir / "matched-protocols.csv", [
        dict(selection=label, **rows[tree])
        for label, tree in comparisons.items()
        for rows, _, _ in results.values()
    ])


if __name__ == "__main__":
    main()
