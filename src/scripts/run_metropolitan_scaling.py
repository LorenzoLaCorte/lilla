"""Search QCNC protocol spaces on homogeneous 10-km metropolitan links."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from src.optimization.gp_asymmetric_x_state import (
    NO_CUTOFF, ROOT, NumericalPolicy, atomic_json, decode_protocol, stable_id,
)
from src.scripts.gp_x_state import metropolitan_cases
from src.scripts.run_interplay import KeyRateEvaluator, SlotScenario, write_csv
from src.types.protocol_types import SwapTreeVertex, assign_dists_to_tree
from src.utils.gp_utils import (
    get_asym_protocol_space, get_asym_protocol_space_size, sample_asymmetric_protocol_distillations,
)


LINKS = (4, 8, 16)
BETAS = (0, 1, 2)
OUTPUT = ROOT / "backup" / "analyses" / "metropolitan-skr" / "chain-scaling"


class ProtocolEvaluator(KeyRateEvaluator):
    """Run the existing Bayesian tree search with the cutoff disabled."""

    def _decode_cutoff(self, coordinate):
        return None

    @staticmethod
    def decode_protocol(point, nodes, max_dists, seed):
        spans = nodes - 1
        if spans < 16:
            return decode_protocol(point, nodes, max_dists, seed)

        # Index the Catalan space directly instead of retaining 9.7 million trees.
        rounds, shape, center, spread = point[:4]
        rank = round(shape * (get_asym_protocol_space_size(nodes, 0) - 1))
        tree = tree_at_rank(spans, rank)
        tree.label_vertices()
        vertices = 2 * spans - 1
        rng = np.random.default_rng(int(stable_id([seed, nodes, max_dists, point[:4]])[:16], 16))
        placements = sample_asymmetric_protocol_distillations(
            rounds, ((center + 1) * (vertices - 1)) // 2, spread * (vertices - 1),
            vertices, max_dists, rng=rng,
        )
        return assign_dists_to_tree(tree, placements).get_sequence()


def tree_at_rank(spans, rank):
    if spans == 1:
        return SwapTreeVertex()
    # Order splits from most asymmetric to most balanced at each vertex.
    for left in sorted(range(1, spans), key=lambda n: min(n, spans - n)):
        right = spans - left
        right_count = get_asym_protocol_space_size(right + 1, 0)
        split_count = get_asym_protocol_space_size(left + 1, 0) * right_count
        if rank < split_count:
            left_rank, right_rank = divmod(rank, right_count)
            return SwapTreeVertex(left=tree_at_rank(left, left_rank),
                                  right=tree_at_rank(right, right_rank))
        rank -= split_count
    raise ValueError("swap-tree rank is outside the protocol space")


def metropolitan_scenario(links, *, revised_hardware=False):
    case = next(case for case in metropolitan_cases(revised_10km=revised_hardware)
                if case.label == "metro_10km_f97_uniform")
    reference = case.scenario
    return SlotScenario(
        **dict(vars(reference), nodes=links + 1,
               pauli_mode_decay_rates=reference.pauli_mode_decay_rates[0],
               amplitude_damping_rate=reference.amplitude_damping_rate[0]),
        bin_seconds=case.hardware["slot_seconds"],
    )


def result_fields(rows, slot_seconds):
    converged = [row for row in rows if row["status"] == "complete"]
    best = max(converged, key=lambda row: row["key_rate_bps"], default=None)
    fields = dict(evaluated=len(rows), converged=len(converged),
                  evaluation_seconds=sum(row["seconds"] for row in rows))
    if best is not None:
        metrics = best["metrics"]
        fields.update(skr_bps=best["key_rate_bps"], mean_wait_seconds=metrics["mean_time"] * slot_seconds,
                      secret_fraction=metrics["secret_fraction"], protocol=best["protocol"])
    return fields


def run_case(args, links, beta, size, enumerate_all):
    scenario = metropolitan_scenario(links)
    directory = args.output_dir / f"beta-{beta}" / f"links-{links}"
    run = ProtocolEvaluator(scenario, NumericalPolicy(), directory, max_dists=beta,
                            cutoffs=(0,), max_horizon=args.max_horizon, retry_errors=True)
    try:
        run.run_gp(args.shots)
        tasks = dict.fromkeys(step["baseline_task"] for step in run.history)
        gp = result_fields([run.records[task] for task in tasks], scenario.bin_seconds)
        result = dict(beta=beta, links=links, distance_km=10 * links, protocol_space=size,
                      gp_proposals=sum(step.get("kind", "proposal") == "proposal" for step in run.history))
        result.update({f"gp_{key}": value for key, value in gp.items()})
        if enumerate_all:
            protocols = get_asym_protocol_space(scenario.nodes, beta)
            exhaustive = result_fields([run.evaluate(tree, None) for tree in protocols], scenario.bin_seconds)
            result.update({f"exhaustive_{key}": value for key, value in exhaustive.items()})
            complete = exhaustive["converged"] == size
            if complete and "skr_bps" in gp:
                result["skr_gap_bps"] = exhaustive["skr_bps"] - gp["skr_bps"]
            result["exhaustive_status"] = "complete" if complete else "unresolved_candidates"
        else:
            result["exhaustive_status"] = "above_limit"
        atomic_json(directory / "result.json", result)
        print(f"  Bayesian: {gp['converged']}/{gp['evaluated']} distinct protocols converged"
              f" · exhaustive: {result['exhaustive_status']}", flush=True)
    finally:
        run.input_distribution.cache_clear()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--shots", type=int, default=100, help="Bayesian proposals per case")
    parser.add_argument("--enumeration-limit", type=int, default=1000,
                        help="largest protocol space to evaluate exhaustively (0 disables)")
    parser.add_argument("--max-horizon", type=int, default=2**18, help="simulation horizon cap in slots")
    parser.add_argument("--links", type=int, nargs="+", choices=LINKS, default=LINKS)
    parser.add_argument("--beta", type=int, nargs="+", choices=BETAS, default=BETAS)
    parser.add_argument("--plan", action="store_true", help="print protocol counts without simulations")
    args = parser.parse_args(argv)
    if args.shots < 1 or args.enumeration_limit < 0 or not 2 <= args.max_horizon < NO_CUTOFF:
        parser.error("require positive shots, nonnegative enumeration limit and a valid horizon")

    logging.getLogger().setLevel(logging.WARNING)
    for beta in sorted(set(args.beta)):
        for links in sorted(set(args.links)):
            size = get_asym_protocol_space_size(links + 1, beta)
            enumerate_all = size <= args.enumeration_limit
            search = "Bayesian + exhaustive" if enumerate_all else "Bayesian"
            print(f"Beta {beta}, {links} links ({links * 10} km): {size:,} protocols · {search}", flush=True)
            if args.plan:
                continue
            run_case(args, links, beta, size, enumerate_all)
            cases = sorted(args.output_dir.glob("beta-*/links-*/result.json"))
            results = [json.loads(case.read_text()) for case in cases]
            write_csv(args.output_dir / "summary.csv", sorted(results, key=lambda row: (row["beta"], row["links"])))


if __name__ == "__main__":
    main()
