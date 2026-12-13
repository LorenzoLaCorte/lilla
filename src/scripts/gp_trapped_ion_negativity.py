"""Compare brute force, grid BO and free BO on pooled Liu-link negativity/s."""

import argparse
import hashlib
import logging
import math
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.core.pauli_adc.state import RealXState, coordinates_to_matrix
from src.core.pauli_adc.swap_join_sequential_efficient import real_x_attempt_join_sequential_efficient
from src.optimization.gp_asymmetric_x_state import (
    NO_CUTOFF, ROOT, JointEvaluator, NumericalPolicy, atomic_json, cutoff_grid, pooled_metrics,
)
from src.scripts.gp_trapped_ion import IonRepeater, IonScenario, ion_reference, compatible_negativity_digest
from src.utils.gp_utils import get_asym_protocol_space


class NegativityScenario(IonScenario):
    def parameters(self):
        parameters = super().parameters()
        digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        parameters["negativity_runner_digest"] = compatible_negativity_digest(digest)
        return parameters


def negativity(average):
    rho = coordinates_to_matrix(average)
    if abs(np.trace(rho) - 1) > 1e-8 or np.linalg.eigvalsh(rho)[0] < -1e-8:
        raise ValueError("nonphysical pooled delivery state")
    partial_transpose = rho.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
    return float(-np.minimum(np.linalg.eigvalsh(partial_transpose), 0).sum())


class LiuNegativityEvaluator(JointEvaluator):
    score_field = "negativity_per_second"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.simulator = IonRepeater(state_type=RealXState, efficient=True, use_fft=True,
                                     classical_communication=True)
        # Cache within this hardware configuration only. Subchains with equal
        # length and protocol are identical on the homogeneous Liu reference.
        self.input_distribution = lru_cache(maxsize=24)(self._input_distribution)

    def _input_distribution(self, spans, protocol, cutoff, horizon):
        params = dict(self.parameters, protocol=protocol, mt_cut=cutoff, t_trunc=horizon)
        for key in ("p_gen", "lambdas"):
            params[key] = params[key][:spans]
        for key in ("amplitude_damping_rate", "pauli_mode_decay_rates"):
            params[key] = params[key][:spans + 1]
        return self.simulator.asymmetric_heterogeneous_protocol(params, spans)

    def _segment_input(self, start, spans, protocol, cutoff, horizon):
        # Homogeneous inputs share the cache irrespective of the segment origin.
        return self.input_distribution(spans, protocol, cutoff, horizon)

    def evaluate_metrics(self, params):
        """Renew the final operation analytically, truncating only its inputs."""
        protocol, cutoff, horizon = params["protocol"], params["mt_cut"], params["t_trunc"]
        # An explicit reference can override the last cutoff. BO and the
        # exhaustive grid use the same scalar cutoff throughout the tree.
        if isinstance(cutoff, (tuple, list)):
            cutoff, final_cutoff = cutoff
        else:
            final_cutoff = cutoff
        last = protocol[-1]
        spans = self.scenario.nodes - 1
        prefix = protocol[:-1]
        if last.startswith("s"):
            # A live segment is stored at the index of its rightmost span.
            split = int(last[1:]) + 1
            left = tuple(step for step in prefix if int(step[1:]) < split)
            right = tuple(step[0] + str(int(step[1:]) - split)
                          for step in prefix if int(step[1:]) >= split)
            pmf1, states1 = self._segment_input(0, split, left, cutoff, horizon)
            pmf2, states2 = self._segment_input(split, spans - split, right, cutoff, horizon)
            operation, span_delay, nodes = "swap", max(split, spans - split), 3
        else:
            pmf1, states1 = self._segment_input(0, spans, prefix, cutoff, horizon)
            pmf2, states2 = pmf1, states1
            operation, span_delay, nodes = "dist", spans, 2

        coverage = float(pmf1.sum() * pmf2.sum())
        missing = dict(coverage=coverage, mean_time=None, key_rate=None, negativity_per_second=None)
        if coverage < self.policy.coverage:
            return missing
        delay = math.ceil(span_delay * params["span_signal_seconds"] / params["bin_seconds"])
        attempt = real_x_attempt_join_sequential_efficient(
            pmf1, pmf2, states1, states2, operation=operation, cutoff=final_cutoff,
            hardware_success=params["p_swap" if operation == "swap" else "p_distillation"],
            bell_outcomes=params["bell_outcomes"], distillation_strategy=params["distillation_strategy"],
            node_pauli_rates=params["pauli_mode_decay_rates"][:nodes],
            node_adc_rates=params["amplitude_damping_rate"][:nodes], communication_time=delay,
        )
        success = float(attempt.valid_success.sum())
        if success <= 0:
            return missing
        # For independent full restarts E[T_delivery] = E[T_attempt]/P(success).
        # A cutoff rejection is timestamped at the earlier readiness time.
        t = np.arange(horizon) + delay
        duration = np.sum(t * (attempt.valid_success + attempt.valid_failure)
                          + (t + final_cutoff) * attempt.cutoff_failure)
        mean = float(duration / success)
        average = attempt.weighted_success.sum(axis=0) / success
        if operation == "swap":
            average[[1, 3, 4, 5]] *= (4 * params["swap_bell_fidelity"] - 1) / 3
        metrics = pooled_metrics(average, mean, coverage)
        metrics["negativity"] = negativity(average)
        metrics[self.score_field] = metrics["negativity"] / (mean * params["bin_seconds"])
        metrics["key_rate_bps"] = metrics["key_rate"] / params["bin_seconds"]
        return metrics

    def run_brute_force(self):
        # Group by cutoff to reuse the same input distributions between trees.
        protocols = get_asym_protocol_space(self.scenario.nodes, self.max_dists)
        for cutoff in (*self.cutoffs, None):
            for protocol in protocols:
                self.evaluate(protocol, cutoff)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/x_state_gp/liu-negativity")
    parser.add_argument("--spans", type=int, nargs="+", choices=(2, 4), default=[2, 4])
    parser.add_argument("--gp-shots", type=int, default=500)
    parser.add_argument("--max-horizon", type=int, default=2**18,
                        help="Maximum horizon in bins for inputs to the final operation")
    parser.add_argument("--bin-ms", type=float, default=5)
    args = parser.parse_args(argv)
    if not 0 < args.bin_ms <= 10 or args.gp_shots < 1 or not 2 <= args.max_horizon < NO_CUTOFF:
        parser.error("require 0 < bin-ms <= 10, positive gp-shots and a valid horizon")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.out_dir / "run.log"), logging.StreamHandler()],
                        force=True)
    dt = args.bin_ms / 1000
    cutoffs = cutoff_grid(round(.010 / dt), round(10 / dt), 9)
    for spans in dict.fromkeys(args.spans):
        scenario = NegativityScenario(**vars(replace(ion_reference(dt), nodes=spans + 1)))
        for mode in ("grid", "free"):
            output = args.out_dir / f"{10 * spans}km" / mode
            run = LiuNegativityEvaluator(
                scenario, NumericalPolicy(), output, cutoffs=cutoffs,
                max_horizon=args.max_horizon,
                free_cutoff_bounds=(1, cutoffs[-1]) if mode == "free" else None,
            )
            if mode == "grid":
                if spans == 4:
                    reference = run.evaluate(("s0", "s2", "s1"), (round(.135 / dt), round(.055 / dt)))
                    atomic_json(output / "balanced_mixed_cutoff.json", reference)
                    logging.info("40 km balanced mixed-cutoff reference: %s, negativity/s=%s",
                                 reference["status"], reference[run.score_field])
                logging.info("%d km: starting brute force, %d cutoff policies", 10 * spans, len(cutoffs) + 1)
                run.run_brute_force()
                run.summarize("bf", args.gp_shots)
            logging.info("%d km: starting %s BO, %d proposals", 10 * spans, mode, args.gp_shots)
            run.run_gp(args.gp_shots)
            summary = run.summarize("both" if mode == "grid" else "gp", args.gp_shots)
            for key in ("brute_force", "gp"):
                group = summary.get(key)
                if group:
                    logging.info("%d km %s %s: %d complete, %d unresolved, best=%s",
                                 10 * spans, mode, key, group["complete"], group["unresolved"], group["best"])
            run.input_distribution.cache_clear()


if __name__ == "__main__":
    main()
