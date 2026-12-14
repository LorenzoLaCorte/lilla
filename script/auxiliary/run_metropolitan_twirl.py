"""Measure the BBM92 cost of choosing Fig. 3 trees with a twirled proxy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import fcntl
import json
import logging
import math
from pathlib import Path

import numpy as np

from src.core.pauli_adc.state import RealXState
from src.core.repeater_algorithm import RepeaterChainEvaluation
from src.core.werner.state import WernerState
from src.optimization.gp_asymmetric_x_state import JointEvaluator, NO_CUTOFF, atomic_json, pooled_metrics
from src.scripts.gp_trapped_ion import IonRepeater
from src.scripts.gp_trapped_ion_negativity import negativity
from src.scripts.run_interplay import SlotScenario, write_csv
from src.utils.utility_functions import fid_to_werner, get_mean_waiting_time
from src.scripts.run_metropolitan_scaling import ProtocolEvaluator
from src.utils.gp_utils import get_asym_protocol_space, get_asym_protocol_space_size

from script.paper import REFERENCE, RUNS
from script.paper.run_metropolitan_damping import REFERENCES, evaluate_protocols, memory_regimes


BETA = 2
NODES = 5
MODELS = ("with-ad", "without-ad")
PROXY = "pauli-twirled"
OUTPUT_TWIRL = "output-twirled"
STORAGE_DESCRIPTION = "Local Pauli twirl of the composed memory channel for each storage duration"
OUTPUT_DESCRIPTION = "Full storage channel with a bilateral Pauli twirl after each successful swap and DEJMPS round"
WERNER_DESCRIPTION = "Full storage channel with a Phi+-preserving Werner twirl after each successful swap and DEJMPS round"
SCALAR_DESCRIPTION = "WernerState with isotropic per-node decay matched to the initial fidelity slope"
SHARDS = 8
OUTPUT = RUNS / "metropolitan-twirl"


class WernerScenario(SlotScenario):
    def parameters(self):
        # Average the three local Pauli decay rates in inverse slots.
        # Amplitude damping adds kappa/2, kappa/2 and kappa respectively.
        rate = (sum(self.pauli_mode_decay_rates) + 2 * self.amplitude_damping_rate) / 3
        return dict(
            p_gen=[self.p_gen] * (self.nodes - 1), p_swap=self.p_swap,
            w0=[fid_to_werner(self.fidelity)] * (self.nodes - 1),
            t_coh=[1 / rate] * self.nodes, bin_seconds=self.bin_seconds,
            cut_type="memory_time", p_distillation=1.0,
        )


class WernerEvaluator(JointEvaluator):
    score_field = "key_rate_bps"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.simulator = RepeaterChainEvaluation(
            state_type=WernerState, efficient=True, use_fft=True,
            classical_communication=self.scenario.classical_communication,
        )

    def evaluate_metrics(self, params):
        pmf, weights = self.simulator.asymmetric_heterogeneous_protocol(params, self.scenario.nodes - 1)
        coverage = float(pmf.sum())
        if coverage < self.policy.coverage:
            return dict(coverage=coverage, mean_time=None, key_rate=None)
        w = float(np.sum(pmf * weights) / coverage)
        mean = float(get_mean_waiting_time(pmf, extrapolation=False))
        # Convert only the delivered scalar to the common BBM92 observables.
        metrics = pooled_metrics(np.array([1, 0, 0, w, w, -w]), mean, coverage)
        metrics["key_rate_bps"] = metrics["key_rate"] / params["bin_seconds"]
        return metrics


def pauli_twirl(scenario):
    """Keep each diagonal Pauli contraction and remove the population shift."""
    x, y, z = scenario.pauli_mode_decay_rates
    relaxation = scenario.amplitude_damping_rate
    return replace(scenario, amplitude_damping_rate=0,
                   pauli_mode_decay_rates=(x + relaxation / 2, y + relaxation / 2, z + relaxation))


class OutputTwirlRepeater(IonRepeater):
    werner = False

    def twirl(self, states):
        states[..., 1:3] = 0
        if self.werner:
            # Preserve Phi+ overlap and equalize the other three Bell weights.
            omega = (states[..., 3] + states[..., 4] - states[..., 5]) / 3
            states[..., 3] = states[..., 4] = omega
            states[..., 5] = -omega

    def compute_unit(self, parameters, pmf1, sf1, pmf2=None, sf2=None,
                     unit_kind="swap", step_size=1, t_c=1):
        pmf, states = super().compute_unit(parameters, pmf1, sf1, pmf2, sf2,
                                           unit_kind, step_size, t_c)
        self.twirl(states)
        return pmf, states


class WernerOutputRepeater(OutputTwirlRepeater):
    werner = True


class OutputTwirlEvaluator(ProtocolEvaluator):
    repeater = OutputTwirlRepeater

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.simulator = self.repeater(
            state_type=RealXState, efficient=True, use_fft=True, classical_communication=True,
        )

    def evaluate_metrics(self, params):
        metrics = super().evaluate_metrics(params)
        if metrics["mean_time"] is not None:
            # The analytic terminal renewal bypasses compute_unit. Both output
            # twirls are linear, so we can project its pooled state here.
            xx = 1 - 2 * metrics["e_x"]
            zz = 1 - 2 * metrics["e_z"]
            yy = 1 + xx + zz - 4 * metrics["fidelity"]
            state = np.array([1, 0, 0, zz, xx, yy])
            self.simulator.twirl(state)
            if self.simulator.werner:
                metrics.update(pooled_metrics(state, metrics["mean_time"], metrics["coverage"]))
                metrics["key_rate_bps"] = metrics["key_rate"] / params["bin_seconds"]
            metrics["negativity"] = negativity(state)
            metrics["negativity_per_second"] = metrics["negativity"] / (
                metrics["mean_time"] * params["bin_seconds"]
            )
        return metrics


class WernerOutputEvaluator(OutputTwirlEvaluator):
    repeater = WernerOutputRepeater


def load_reference(path, protocols):
    rows = {model: {} for model in MODELS}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            tree = tuple(json.loads(row["protocol"]))
            model = row["regime"]
            if row["status"] != "complete" or tree in rows[model]:
                raise ValueError(f"incomplete or duplicate {model} result in {path}: {tree}")
            row["skr_bps"] = float(row["skr_bps"])
            rows[model][tree] = row
    if any(set(results) != set(protocols) for results in rows.values()):
        raise ValueError(f"{path} must contain the complete Table 3 tree space for both models")
    return rows


def proxy_shard(job):
    name, proxy, evaluator, output, max_horizon, index, protocols = job
    logging.getLogger("src.optimization.gp_asymmetric_x_state").setLevel(logging.WARNING)
    return evaluate_protocols(name, proxy, output / "proxy-checkpoints" / f"shard-{index}",
                              BETA, max_horizon, protocols, evaluator=evaluator)


def best_tree(rows):
    return max((tree for tree, row in rows.items() if row["status"] == "complete"),
               key=lambda tree: rows[tree]["skr_bps"], default=None)


def run(args, output, regimes):
    protocols = get_asym_protocol_space(NODES, BETA)
    reference = load_reference(args.reference, protocols)
    full_model, dephasing_model = MODELS
    full_tree = best_tree(reference[full_model])
    dephasing_tree = best_tree(reference[dephasing_model])
    if args.pilot:
        protocols = sorted({*REFERENCES.values(), full_tree, dephasing_tree},
                           key=lambda tree: (len(tree), tree))
    full = regimes[full_model]
    if args.werner_backend:
        name, proxy, evaluator = "werner-backend", WernerScenario(**vars(full)), WernerEvaluator
        description = SCALAR_DESCRIPTION
    elif args.werner_after_operations:
        name, proxy, evaluator = "werner-output-twirled", full, WernerOutputEvaluator
        description = WERNER_DESCRIPTION
    elif args.twirl_after_operations:
        name, proxy, evaluator = OUTPUT_TWIRL, full, OutputTwirlEvaluator
        description = OUTPUT_DESCRIPTION
    else:
        name, proxy, evaluator = PROXY, pauli_twirl(full), ProtocolEvaluator
        description = STORAGE_DESCRIPTION
    longitudinal = full.amplitude_damping_rate + full.pauli_mode_decay_rates[2]
    transverse = full.amplitude_damping_rate / 2 + full.pauli_mode_decay_rates[0]
    metadata = output / "experiment.json"
    if metadata.exists() and json.loads(metadata.read_text())["proxy"] != description:
        raise ValueError(f"{output} contains a different twirl experiment; select another output directory")
    atomic_json(metadata, dict(
        spans=NODES - 1, distance_km=40, beta=BETA, cutoff=None, pilot=args.pilot,
        objective="BBM92 secret-key rate in bits/s", max_input_horizon_bins=args.max_horizon,
        t1_seconds=full.bin_seconds / longitudinal, t2_seconds=full.bin_seconds / transverse,
        proxy=description,
        model_parameters={label: model.parameters() for label, model in (*regimes.items(), (name, proxy))},
        reference_candidates=str(args.reference),
    ))

    jobs = [(name, proxy, evaluator, output, args.max_horizon, i, protocols[i::SHARDS])
            for i in range(min(SHARDS, len(protocols)))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        proxy_rows = {tree: row for shard in pool.map(proxy_shard, jobs) for tree, row in shard.items()}
    proxy_rows = {tree: proxy_rows[tree] for tree in protocols}
    write_csv(output / "candidates.csv", [
        dict(**row, full_skr_bps=reference[full_model][tree]["skr_bps"],
             dephasing_skr_bps=reference[dephasing_model][tree]["skr_bps"])
        for tree, row in proxy_rows.items()
    ])

    proxy_tree = best_tree(proxy_rows)
    selected = {"full": full_tree, "dephasing": dephasing_tree}
    if proxy_tree is not None:
        selected[name] = proxy_tree
    finalists = tuple(dict.fromkeys(selected.values()))
    realized = evaluate_protocols(full_model, full, output / "full-rechecks",
                                  BETA, args.max_horizon, finalists)
    matched = []
    for choice, tree in selected.items():
        for model, rows in ((full_model, realized), (dephasing_model, reference[dephasing_model]),
                            (name, proxy_rows)):
            row = rows[tree]
            matched.append(dict(selected_by=choice, **row))
    write_csv(output / "matched-protocols.csv", matched)

    converged = sum(row["status"] == "complete" for row in proxy_rows.values())
    summary = dict(pilot=args.pilot, tested=len(protocols), proxy_converged=converged,
                   proxy_space_fully_converged=not args.pilot and converged == len(protocols),
                   full_tree=full_tree, dephasing_tree=dephasing_tree, proxy_tree=proxy_tree,
                   full_reference_skr_bps=reference[full_model][full_tree]["skr_bps"])
    if proxy_tree is not None and all(realized[tree]["status"] == "complete" for tree in finalists):
        best_full = realized[full_tree]["skr_bps"]
        deployed = realized[proxy_tree]["skr_bps"]
        for tree in finalists:
            if not math.isclose(realized[tree]["skr_bps"], reference[full_model][tree]["skr_bps"],
                                abs_tol=1e-8, rel_tol=1e-8):
                raise ValueError(f"full-model recheck differs from the Table 3 export for {tree}")
        prediction = proxy_rows[proxy_tree]["skr_bps"]
        ties = [reference[full_model][tree]["skr_bps"] for tree, row in proxy_rows.items()
                if row["status"] == "complete"
                and math.isclose(row["skr_bps"], prediction, rel_tol=1e-10, abs_tol=1e-12)]
        dephasing_deployed = realized[dephasing_tree]["skr_bps"]
        summary.update(full_rechecked_skr_bps=best_full,
                       proxy_predicted_skr_bps=prediction, proxy_realized_skr_bps=deployed,
                       loss_bps=best_full - deployed, loss_percent=100 * (best_full - deployed) / best_full,
                       dephasing_winner_realized_skr_bps=dephasing_deployed,
                       dephasing_winner_loss_percent=100 * (best_full - dephasing_deployed) / best_full,
                       proxy_tied_trees=len(ties), proxy_tie_min_full_skr_bps=min(ties),
                       proxy_tie_max_full_skr_bps=max(ties))
    atomic_json(output / "summary.json", summary)
    print(f"Proxy: {converged:,}/{len(protocols):,} trees converged. Summary in {output / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reference", type=Path, default=REFERENCE / "damping/candidates.csv")
    parser.add_argument("--max-horizon", type=int, default=2**18)
    projection = parser.add_mutually_exclusive_group()
    projection.add_argument("--werner-backend", action="store_true",
                            help="use the scalar Werner backend with one isotropic memory rate")
    projection.add_argument("--werner-after-operations", action="store_true",
                            help="Werner-twirl each heralded swap and DEJMPS output, including the final pair")
    projection.add_argument("--twirl-after-operations", action="store_true",
                        help="use full storage noise and twirl after successful swaps and distillation")
    parser.add_argument("--pilot", action="store_true", help="run only the known placement controls")
    parser.add_argument("--plan", action="store_true", help="print the comparison without evaluating trees")
    args = parser.parse_args()
    if args.workers < 1 or not 2 <= args.max_horizon < NO_CUTOFF:
        parser.error("require a positive worker count and a valid input horizon")
    logging.getLogger().setLevel(logging.WARNING)
    regimes = memory_regimes()
    default_output = OUTPUT.with_name("metropolitan-output-twirl") if args.twirl_after_operations else OUTPUT
    if args.werner_backend:
        default_output = OUTPUT.with_name("metropolitan-werner-backend")
    elif args.werner_after_operations:
        default_output = OUTPUT.with_name("metropolitan-werner-output-twirl")
    output = args.output_dir or (default_output.with_name(f"{default_output.name}-pilot")
                                 if args.pilot else default_output)
    size = get_asym_protocol_space_size(NODES, BETA)
    print(f"40 km, 50 µs slots, deterministic swaps, no cutoff, β={BETA}. "
          f"{'Placement controls' if args.pilot else f'{size:,} proxy trees'} with {args.workers} workers.")
    if args.werner_backend:
        proxy = WernerScenario(**vars(regimes["with-ad"]))
        lifetime = proxy.parameters()["t_coh"][0] * proxy.bin_seconds
        print(f"{SCALAR_DESCRIPTION}. Node lifetime {lifetime:.6f} s, pair lifetime {lifetime/2:.6f} s.")
    elif args.werner_after_operations:
        print(f"{WERNER_DESCRIPTION}. The output twirl adds no delay.")
    elif args.twirl_after_operations:
        print(f"{OUTPUT_DESCRIPTION}. The output twirl adds no delay.")
    else:
        print("The Pauli twirl retains the longitudinal and transverse contractions "
              "at T1=2.40 s and T2=1.71 s and removes the population shift.")
    print(f"Results go to {output}", flush=True)
    if args.plan:
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"another study is already using {output}")
        run(args, output, regimes)


if __name__ == "__main__":
    main()
