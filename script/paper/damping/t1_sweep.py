"""Optimal distillation placement as T1 varies at fixed T2 = 1.71 s (optimistic model, four 10-km links).

By default this evaluates the 429 candidate trees of the archived sweep at 23 values of T1.
With --full it enumerates all 10,935 no-cutoff trees (two rounds per vertex) at four values of T1.
"""
import argparse
import csv
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from src.optimization.gp_asymmetric_x_state import NumericalPolicy
from src.scripts.run_metropolitan_scaling import ProtocolEvaluator, metropolitan_scenario
from src.utils.gp_utils import get_asym_protocol_space

from script.paper import DATA, RUNS

T1S = (None, 80.0, 40.0, 20.0, 14.0, 10.0, 8.0, 7.0, 6.0, 5.0, 4.5, 4.0, 3.6, 3.2, 2.8, 2.40, 2.0, 1.7, 1.4, 1.2,
       1.0, 0.9, 0.855)
FULL_T1S = (4.5, 4.0, 1.0, 0.855)
CANDIDATES = DATA / "damping/t1-sweep/t1-candidates.json"
FIELDS = ("t1", "protocol", "status", "skr_bps", "mean_s", "secret_fraction", "e_x", "e_z", "fidelity")


def scenario(t1):
    """Reference hardware with the transverse decay rate held at bin/T2 while T1 varies."""
    reference = metropolitan_scenario(4, revised_hardware=True)
    x, _, z = reference.pauli_mode_decay_rates
    transverse = x + reference.amplitude_damping_rate / 2
    kappa = 0.0 if t1 is None else reference.bin_seconds / t1
    dephasing = max(transverse - kappa / 2, 0.0)
    return replace(reference, amplitude_damping_rate=kappa, pauli_mode_decay_rates=(dephasing, dephasing, z))


def run(job):
    logging.disable(logging.WARNING)
    t1, full, output = job
    hardware = scenario(t1)
    name = "inf" if t1 is None else f"{t1:g}"
    evaluator = ProtocolEvaluator(hardware, NumericalPolicy(), output / f"t1-{name}", max_dists=2, cutoffs=(0,),
                                  max_horizon=2**18, retry_errors=True)
    protocols = (get_asym_protocol_space(hardware.nodes, 2) if full
                 else [tuple(json.loads(p)) for p in json.loads(CANDIDATES.read_text())])
    rows = []
    try:
        for tree in protocols:
            record = evaluator.evaluate(tree, None)
            row = dict(t1=name, protocol=json.dumps(tree), status=record["status"])
            if record["status"] == "complete":
                m = record["metrics"]
                row.update(skr_bps=record["key_rate_bps"], mean_s=m["mean_time"] * hardware.bin_seconds,
                           secret_fraction=m["secret_fraction"], e_x=m["e_x"], e_z=m["e_z"], fidelity=m["fidelity"])
            rows.append(row)
    finally:
        evaluator.input_distribution.cache_clear()
    with (output / f"t1-{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return name, len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="enumerate all 10,935 trees at four values of T1")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--plan", action="store_true", help="print the design without evaluating trees")
    args = parser.parse_args()
    output = args.output_dir or RUNS / "damping" / ("t1-sweep-full" if args.full else "t1-sweep")
    values = FULL_T1S if args.full else T1S
    if args.plan:
        print(f"T1 values (s): {['inf' if t is None else t for t in values]}\n"
              f"trees per value: {10935 if args.full else len(json.loads(CANDIDATES.read_text()))}\noutput: {output}")
        return
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run, [(t, args.full, output) for t in values]):
            print(*result, flush=True)


if __name__ == "__main__":
    main()
