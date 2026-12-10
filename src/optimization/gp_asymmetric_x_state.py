"""Sequential, resumable joint protocol/uniform-cutoff search for real-X states.

Exhaustive enumeration uses a finite logarithmic grid. BO can use that grid
or explore a continuous log coordinate rounded to integer time bins. Every
BO proposal is also evaluated without a cutoff. Unresolved evaluations never
become zero-key observations.
See docs/gp_x_state.md for the model, commands, and checkpoint contract.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import platform
import time

import numpy as np
import scipy
import sklearn
import skopt
from skopt import Optimizer
from skopt.space import Categorical, Integer, Real, Space
from skopt.utils import cook_estimator

from src.core.pauli_adc.state import RealXState
from src.core.pauli_adc.swap_join import canonical_node_adc_rates, canonical_node_pauli_rates
from src.core.repeater_algorithm import RepeaterChainEvaluation
from src.types.repeater_types import validate_heterogeneous_parameters
from src.utils.gp_utils import (
    get_asym_protocol_space,
    get_asym_protocol_space_size,
    get_protocol_from_center_spacing_symmetricity,
)
from src.utils.utility_functions import get_mean_waiting_time


ROOT = Path(__file__).resolve().parents[2]
NO_CUTOFF = int(np.iinfo(np.int32).max)
SCHEMA_VERSION = 1
LOG = logging.getLogger(__name__)
# The original digest included this entire driver. Preserve grid checkpoints
# from the previous driver when the simulator, metrics and decoder dependencies
# match the original sources. The saved GP trajectory is also checked on replay.
LEGACY_GRID_DIGEST = "1c2d5845d16ac3162a1c365d6c18c56e92ed93e4134e0797e46e3c8731308024"
LEGACY_GRID_DEPENDENCIES = "d78adc5de06447fb09fbb2b378f6d6cfcd9b7c1268897ccd514d5db8599cff74"


@dataclass(frozen=True)
class Scenario:
    nodes: int = 5
    fidelity: float = 0.964
    p_gen: float | tuple[float, ...] = 0.00092
    p_swap: float = 0.85
    pauli_mode_decay_rates: tuple = (1 / 1_400_000,) * 3
    amplitude_damping_rate: float | tuple[float, ...] = 0.0
    classical_communication: bool = True

    def parameters(self) -> dict:
        """Canonical per-node/per-link arrays also handle homogeneous scenarios."""
        if self.nodes < 2 or not 0 <= self.fidelity <= 1:
            raise ValueError("nodes must be >=2 and source fidelity must lie in [0,1]")
        if not np.isfinite(self.p_swap) or not 0 < self.p_swap <= 1:
            raise ValueError("p_swap must lie in (0,1]")
        probabilities = np.asarray(self.p_gen, dtype=float)
        if probabilities.ndim == 0:
            probabilities = np.full(self.nodes - 1, float(probabilities))
        if not np.all(np.isfinite(probabilities)) or np.any(probabilities <= 0):
            raise ValueError("p_gen must contain finite, strictly positive probabilities")
        other = (1 - self.fidelity) / 3
        parameters = dict(
            p_gen=probabilities.tolist(), p_swap=self.p_swap,
            lambdas=[[self.fidelity, other, other, other] for _ in range(self.nodes - 1)],
            pauli_mode_decay_rates=canonical_node_pauli_rates(
                self.pauli_mode_decay_rates, self.nodes
            ).tolist(),
            amplitude_damping_rate=canonical_node_adc_rates(
                self.amplitude_damping_rate, self.nodes
            ).tolist(),
            bell_outcomes="all_corrected", distillation_strategy="dejmps",
            cut_type="memory_time", p_distillation=1.0,
        )
        validate_heterogeneous_parameters(parameters, self.nodes - 1, RealXState)
        return parameters


@dataclass(frozen=True)
class NumericalPolicy:
    initial_horizon: int = 0  # 0 chooses a generation-scale power of two
    coverage: float = 0.999
    mean_rtol: float = 0.002
    metric_atol: float = 0.00002
    rate_rtol: float = 0.005
    rate_atol: float = 1e-12

    def validate(self) -> None:
        if self.initial_horizon < 0 or not 0 < self.coverage < 1:
            raise ValueError("initial_horizon must be >=0; coverage must lie in (0,1)")
        tolerances = (self.mean_rtol, self.metric_atol, self.rate_rtol, self.rate_atol)
        if any(not math.isfinite(value) or value <= 0 for value in tolerances):
            raise ValueError("convergence tolerances must be finite and positive")


def cutoff_grid(lower: int, upper: int, points: int) -> tuple[int, ...]:
    if not 1 <= lower <= upper < NO_CUTOFF or points < 1:
        raise ValueError("require 1 <= cutoff_min <= cutoff_max < 2**31-1 and points >=1")
    if lower != upper and points < 2:
        raise ValueError("at least two grid points are needed for distinct bounds")
    return tuple(sorted(set(int(round(value)) for value in np.geomspace(lower, upper, points))))


def stable_id(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def physics_digest(*, include_driver=True) -> str:
    """Invalidate persisted observations when evaluation/decoding code changes."""
    digest = hashlib.sha256()
    paths = list((ROOT / "src" / "core").rglob("*.py")) + [
        ROOT / "src/utils/gp_utils.py",
        ROOT / "src/utils/utility_functions.py", ROOT / "src/types/protocol_types.py",
        ROOT / "src/types/repeater_types.py",
    ]
    if include_driver:
        paths.append(Path(__file__))
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def decode_protocol(point, nodes: int, max_dists: int, seed: int) -> tuple[str, ...]:
    """A local RNG makes the four-coordinate decoder independent of call order.

    The cutoff coordinate is excluded: changing only the cutoff preserves the
    decoded protocol. Legacy callers keep their existing global-RNG behavior.
    """
    kappa, gamma, eta, tau = int(point[0]), *(float(x) for x in point[1:4])
    decoder_seed = int(stable_id([seed, nodes, max_dists, kappa, gamma, eta, tau])[:16], 16)
    return tuple(get_protocol_from_center_spacing_symmetricity(
        nodes, max_dists, gamma, kappa, eta, tau,
        rng=np.random.default_rng(decoder_seed),
    ))


def search_dimensions(nodes: int, max_dists: int, cutoffs: tuple[int, ...],
                      free_cutoff_bounds=None):
    if free_cutoff_bounds is not None:
        cutoff_dimension = Real(0.0, math.log1p(free_cutoff_bounds[1]), name="log1p_cutoff")
    elif len(cutoffs) > 1:
        cutoff_dimension = Integer(0, len(cutoffs) - 1, name="log_cutoff_index")
    else:
        cutoff_dimension = Categorical([0], name="log_cutoff_index")
    return [
        Integer(0, (2 * (nodes - 1) - 1) * max_dists, name="rounds of distillation")
        if max_dists else Categorical([0], name="rounds of distillation"),
        Real(0, 1, name="gamma"), Real(-1, 1, name="eta"), Real(0, 1, name="tau"),
        cutoff_dimension,
    ]


def physical_metrics(pmf, states) -> dict:
    coverage = float(np.sum(pmf))
    if coverage <= 0:
        return dict(coverage=coverage, mean_time=None, key_rate=None)
    average = np.sum(pmf[:, None] * states, axis=0) / coverage
    mean = float(get_mean_waiting_time(pmf, extrapolation=False))
    return pooled_metrics(average, mean, coverage)


def pooled_metrics(average, mean, coverage):
    """BB84 diagnostics for the pooled delivery state and mean time in bins."""
    e_x, e_z = (float(x) for x in np.clip((1 - average[[4, 3]]) / 2, 0, 1))

    def entropy(value):
        return 0.0 if value in (0.0, 1.0) else (
            -value * math.log2(value) - (1 - value) * math.log2(1 - value)
        )

    fraction = max(0.0, 1 - entropy(e_x) - entropy(e_z))
    metrics = dict(
        coverage=coverage, mean_time=mean, generation_rate=1 / mean,
        fidelity=float((1 + average[3] + average[4] - average[5]) / 4),
        e_x=e_x, e_z=e_z, secret_fraction=fraction, key_rate=fraction / mean,
    )
    if not all(math.isfinite(value) for value in metrics.values()) or mean <= 0:
        raise FloatingPointError("nonfinite or nonpositive physical metric")
    return metrics


def metrics_converged(previous, current, policy: NumericalPolicy) -> bool:
    if previous is None or min(previous["coverage"], current["coverage"]) < policy.coverage:
        return False
    if previous["mean_time"] is None or current["mean_time"] is None:
        return False
    if abs(previous["mean_time"] / current["mean_time"] - 1) > policy.mean_rtol:
        return False
    if any(abs(previous[key] - current[key]) > policy.metric_atol
           for key in ("e_x", "e_z", "fidelity", "secret_fraction")):
        return False
    rates = ["key_rate"]
    if "negativity_per_second" in current:
        if abs(previous["negativity"] - current["negativity"]) > policy.metric_atol:
            return False
        rates.append("negativity_per_second")
    return all(abs(previous[key] - current[key]) <= policy.rate_atol + policy.rate_rtol * abs(current[key])
               for key in rates)


class EvaluationBudgetReached(Exception):
    """Stop between protocol/cutoff evaluations, retaining all checkpoints."""


class JointEvaluator:
    decode_protocol = staticmethod(decode_protocol)
    score_field = "key_rate"

    def evaluate_metrics(self, params):
        pmf, states = self.simulator.asymmetric_heterogeneous_protocol(params, self.scenario.nodes - 1)
        return physical_metrics(pmf, states)

    def __init__(self, scenario: Scenario, policy: NumericalPolicy, output_dir: Path,
                 *, max_dists=1, cutoffs=(1, 10, 100), seed=42, initial_points=20,
                 max_horizon=2**20, max_evaluations=None, retry_errors=False,
                 free_cutoff_bounds=None):
        policy.validate()
        if max_dists < 0 or initial_points < 1 or not 2 <= max_horizon < NO_CUTOFF:
            raise ValueError("invalid distillation bound, initial points, or maximum horizon")
        if not 0 <= seed < 2**32:
            raise ValueError("seed must be in [0,2**32)")
        if max_evaluations is not None and max_evaluations < 0:
            raise ValueError("max_evaluations must be nonnegative")
        if not cutoffs or any(int(c) != c or not 0 <= c < NO_CUTOFF for c in cutoffs):
            raise ValueError("finite cutoffs must be nonnegative integer time bins")
        if free_cutoff_bounds is not None:
            lower, upper = free_cutoff_bounds
            if not 1 <= lower <= upper < NO_CUTOFF or any(int(c) != c for c in (lower, upper)):
                raise ValueError("free search requires integer bounds with 1 <= min <= max < 2**31-1")
            free_cutoff_bounds = (int(lower), int(upper))
        self.scenario, self.policy = scenario, policy
        self.parameters = scenario.parameters()
        self.output_dir = Path(output_dir)
        self.max_dists, self.cutoffs = max_dists, tuple(sorted({int(c) for c in cutoffs}))
        self.free_cutoff_bounds = free_cutoff_bounds
        self.seed, self.initial_points = seed, initial_points
        self.max_horizon, self.max_evaluations = max_horizon, max_evaluations
        self.retry_errors = retry_errors
        self.new_evaluations = 0
        self.attempted = set()
        identity = dict(
            schema_version=SCHEMA_VERSION, physics_digest=physics_digest(),
            parameters=self.parameters, classical_communication=scenario.classical_communication,
            numerical_policy=asdict(policy), max_dists=max_dists, cutoffs=list(self.cutoffs),
            seed=seed, initial_points=initial_points,
            versions=dict(python=platform.python_version(), numpy=np.__version__,
                          scipy=scipy.__version__, sklearn=sklearn.__version__, skopt=skopt.__version__),
        )
        if self.score_field != "key_rate":
            identity["objective"] = self.score_field
        if free_cutoff_bounds is not None:
            identity["free_cutoff_bounds"] = list(free_cutoff_bounds)
        metadata_path = self.output_dir / "settings.json"
        if metadata_path.exists():
            saved = json.loads(metadata_path.read_text())
            previous_digest = saved.get("physics_digest")
            legacy_grid = (free_cutoff_bounds is None and 0 not in self.cutoffs
                           and previous_digest == LEGACY_GRID_DIGEST)
            previous_skr = previous_digest == "19812ec8db744e2811a5a7578dc41b4bd777426c7e53c92e9c999ca9348422a9"
            if (self.score_field == "key_rate" and (legacy_grid or previous_skr)
                    and physics_digest(include_driver=False) == LEGACY_GRID_DEPENDENCIES):
                identity["physics_digest"] = previous_digest
            # The decoder hook preserves the default decoder and its observations.
            if (type(self).decode_protocol is decode_protocol
                    and previous_digest == "58854fe0d1b01bcfceeabd423510258ee77ad921a43a44587a3615b2ea91e3ef"
                    and physics_digest(include_driver=False) == "d78adc5de06447fb09fbb2b378f6d6cfcd9b7c1268897ccd514d5db8599cff74"):
                identity["physics_digest"] = previous_digest
            if saved != dict(identity, fingerprint=stable_id(identity)):
                raise ValueError(f"Incompatible checkpoint settings in {self.output_dir}; use a new directory")
        else:
            atomic_json(metadata_path, dict(identity, fingerprint=stable_id(identity)))
        self.fingerprint = stable_id(identity)
        # max_horizon is a resource limit, not an acceptance tolerance: raising
        # it resumes unresolved tails while preserving converged observations.
        atomic_json(self.output_dir / "invocation.json", dict(
            max_horizon=max_horizon, max_evaluations=max_evaluations, retry_errors=retry_errors,
        ))
        self.records = {}
        for path in sorted((self.output_dir / "evaluations").glob("*.json")):
            record = json.loads(path.read_text())
            if record["fingerprint"] != self.fingerprint:
                raise ValueError(f"Incompatible evaluation {path}")
            self.records[record["task_id"]] = record
        history_path = self.output_dir / "gp_history.json"
        self.history = json.loads(history_path.read_text()) if history_path.exists() else []
        self.simulator = RepeaterChainEvaluation(
            state_type=RealXState, efficient=True, use_fft=True,
            classical_communication=scenario.classical_communication,
        )

    def task_id(self, protocol, cutoff):
        return stable_id([self.fingerprint, list(protocol), cutoff])

    def save(self, record):
        atomic_json(self.output_dir / "evaluations" / f"{record['task_id']}.json", record)
        self.records[record["task_id"]] = record

    def evaluate(self, protocol, cutoff):
        task_id = self.task_id(protocol, cutoff)
        previous = self.records.get(task_id)
        if previous:
            if previous["status"] == "complete" or task_id in self.attempted:
                return previous
            if previous["status"] == "error" and not self.retry_errors:
                return previous
            if previous.get("horizon", 0) >= self.max_horizon:
                return previous
        if self.max_evaluations is not None and self.new_evaluations >= self.max_evaluations:
            raise EvaluationBudgetReached
        self.attempted.add(task_id)
        self.new_evaluations += 1
        record = previous or dict(
            task_id=task_id, fingerprint=self.fingerprint, protocol=list(protocol),
            cutoff=cutoff, attempts=[], seconds=0.0,
        )
        record.update(status="running", key_rate=None)
        record[self.score_field] = None
        record.pop("error", None)
        attempts = record["attempts"]
        horizon = self.policy.initial_horizon or 2**int(math.ceil(math.log2(
            max(2, 8 / min(self.parameters["p_gen"]))
        )))
        if attempts:
            horizon = attempts[-1]["horizon"] * 2
        horizon = min(horizon, self.max_horizon)
        LOG.info("Evaluating %s cutoff=%s (new evaluation %d)", protocol, cutoff, self.new_evaluations)
        try:
            while True:
                params = dict(self.parameters, protocol=tuple(protocol), t_trunc=horizon,
                              mt_cut=NO_CUTOFF if cutoff is None else cutoff)
                started = time.perf_counter()
                metrics = self.evaluate_metrics(params)
                record["seconds"] += time.perf_counter() - started
                prior_metrics = attempts[-1]["metrics"] if attempts else None
                attempts.append(dict(horizon=horizon, metrics=metrics))
                record.update(horizon=horizon, metrics=metrics)
                if metrics_converged(prior_metrics, metrics, self.policy):
                    record.update(status="complete", key_rate=metrics["key_rate"])
                    record[self.score_field] = metrics[self.score_field]
                elif horizon >= self.max_horizon:
                    record["status"] = "horizon_limited"
                self.save(record)
                if record["status"] != "running":
                    break
                horizon = min(horizon * 2, self.max_horizon)
        except (ValueError, FloatingPointError, MemoryError, OverflowError) as error:
            record.update(status="error", key_rate=None, error=f"{type(error).__name__}: {error}")
            self.save(record)
            LOG.warning("Unresolved evaluation %s: %s", task_id, record["error"])
        return record

    def _optimizer(self):
        dimensions = search_dimensions(
            self.scenario.nodes, self.max_dists, self.cutoffs, self.free_cutoff_bounds
        )
        estimator = cook_estimator("GP", space=Space(dimensions), random_state=self.seed, noise=1e-10)
        return Optimizer(
            dimensions, base_estimator=estimator, n_initial_points=self.initial_points,
            model_queue_size=1,
            acq_func="LCB", acq_func_kwargs={"kappa": 1.96},
            acq_optimizer="sampling", acq_optimizer_kwargs={"n_points": 2048},
            random_state=self.seed,
        )

    def _proposal(self, optimizer, fallback, index):
        if index == 0 and (self.free_cutoff_bounds is not None or self.cutoffs[0] == 0):
            # The balanced swap-only tree gives the zero cutoff a fixed probe.
            return [0, 1.0, 0.0, 0.0, 0]
        # After an unresolved proposal, explore randomly without inventing an
        # objective value. Otherwise ask() would propose the same point again.
        point = optimizer.space.rvs(random_state=optimizer.rng)[0] if fallback else optimizer.ask()
        cutoff_coordinate = float(point[4]) if self.free_cutoff_bounds is not None else int(point[4])
        return [int(point[0]), *(float(x) for x in point[1:4]), cutoff_coordinate]

    def _decode_cutoff(self, coordinate):
        if self.free_cutoff_bounds is None:
            return self.cutoffs[coordinate]
        if coordinate == 0:
            return 0
        lower, upper = self.free_cutoff_bounds
        return min(upper, max(lower, round(math.expm1(coordinate))))

    def run_gp(self, shots):
        optimizer = self._optimizer()
        fallback = False
        proposals = 0
        # Replay the actual proposal/tell sequence, including skipped failures,
        # to reproduce RNG and GP state without loading executable pickle files.
        for step in self.history:
            point = step["point"]
            if step.get("kind", "proposal") == "proposal":
                if self._proposal(optimizer, fallback, proposals) != point:
                    raise ValueError("GP replay differs from checkpoint; use a new output directory")
                proposals += 1
            if step["objective"] is not None:
                optimizer.tell(point, step["objective"])
            fallback = step["objective"] is None
        # A larger resource cap can resolve old proposals. Append new tells;
        # never rewrite the history used to generate later saved proposals.
        recovered = {step["finite_task"] for step in self.history
                     if step["objective"] is not None}
        for step in list(self.history):
            if step["finite_task"] in recovered:
                continue
            finite = self.records[step["finite_task"]]
            finite = self.evaluate(finite["protocol"], finite["cutoff"])
            if finite["status"] == "complete":
                recovery = dict(step, kind="recovery", objective=-finite[self.score_field])
                self.history.append(recovery)
                atomic_json(self.output_dir / "gp_history.json", self.history)
                optimizer.tell(step["point"], recovery["objective"])
                recovered.add(step["finite_task"])
                fallback = False
        # Recover baseline evaluations too, though they are never GP observations.
        for task_id in sorted({step["baseline_task"] for step in self.history}):
            baseline = self.records[task_id]
            self.evaluate(baseline["protocol"], None)
        for index in range(proposals, shots):
            point = self._proposal(optimizer, fallback, index)
            protocol = self.decode_protocol(point, self.scenario.nodes, self.max_dists, self.seed)
            finite = self.evaluate(protocol, self._decode_cutoff(point[4]))
            baseline = self.evaluate(protocol, None)
            objective = -finite[self.score_field] if finite["status"] == "complete" else None
            self.history.append(dict(
                point=point, finite_task=finite["task_id"], baseline_task=baseline["task_id"],
                objective=objective,
            ))
            atomic_json(self.output_dir / "gp_history.json", self.history)
            if objective is not None:
                optimizer.tell(point, objective)
            fallback = objective is None
            LOG.info("GP proposal %d/%d: finite=%s no-cutoff=%s", index + 1, shots,
                     finite[self.score_field], baseline[self.score_field])

    def run_brute_force(self):
        for protocol in get_asym_protocol_space(self.scenario.nodes, self.max_dists):
            for cutoff in (*self.cutoffs, None):
                self.evaluate(protocol, cutoff)

    def summarize(self, optimizer, shots):
        def group(task_ids, expected):
            rows = [self.records[key] for key in sorted(set(task_ids)) if key in self.records]
            completed = [row for row in rows if row["status"] == "complete"]
            best = max(completed, key=lambda row: row[self.score_field], default=None)
            return dict(
                expected=expected, evaluated=len(rows), complete=len(completed),
                unresolved=len(rows) - len(completed),
                search_complete=len(completed) == expected,
                best=None if best is None else {key: best[key] for key in
                    ("task_id", "protocol", "cutoff", "key_rate", self.score_field, "horizon", "metrics")},
            )

        finite_ids = {step["finite_task"] for step in self.history}
        baseline_ids = {step["baseline_task"] for step in self.history}
        proposals = sum(step.get("kind", "proposal") == "proposal" for step in self.history)
        summary = dict(
            fingerprint=self.fingerprint, optimizer=optimizer, requested_gp_shots=shots,
            completed_gp_proposals=proposals, new_evaluations=self.new_evaluations,
            cached_evaluations=len(self.records), cutoffs=list(self.cutoffs),
            gp_cutoff_search="free" if self.free_cutoff_bounds is not None else "grid",
            gp_positive_cutoff_bounds=self.free_cutoff_bounds,
            gp=group(finite_ids | baseline_ids, len(finite_ids | baseline_ids)),
            gp_finite=group(finite_ids, len(finite_ids)),
            gp_no_cutoff=group(baseline_ids, len(baseline_ids)),
        )
        if self.score_field != "key_rate":
            summary["objective"] = self.score_field
        summary["gp"]["search_complete"] &= proposals >= shots
        if optimizer in ("bf", "both"):
            protocols = get_asym_protocol_space(self.scenario.nodes, self.max_dists)
            summary["brute_force"] = group(
                (self.task_id(protocol, cutoff) for protocol in protocols
                 for cutoff in (*self.cutoffs, None)),
                get_asym_protocol_space_size(self.scenario.nodes, self.max_dists) * (len(self.cutoffs) + 1),
            )
            best_gp, best_bf = summary["gp"]["best"], summary["brute_force"]["best"]
            reference_complete = summary["brute_force"]["search_complete"]
            same_cutoff_space = self.free_cutoff_bounds is None
            summary["comparison"] = dict(
                reference_complete=reference_complete,
                same_cutoff_space=same_cutoff_space,
                gp_to_bf_ratio=(best_gp[self.score_field] / best_bf[self.score_field]
                                if same_cutoff_space and reference_complete and best_gp and best_bf
                                and best_bf[self.score_field] > 0 else None),
                absolute_gap=(best_bf[self.score_field] - best_gp[self.score_field]
                              if same_cutoff_space and reference_complete and best_gp and best_bf else None),
                scope="all swap trees and per-vertex distillations on the configured cutoff grid",
            )
        atomic_json(self.output_dir / "summary.json", summary)
        return summary


def run_search(scenario: Scenario, policy: NumericalPolicy, output_dir: Path, *,
               optimizer="gp", shots=100, **kwargs):
    if optimizer not in ("gp", "bf", "both") or shots < 1:
        raise ValueError("optimizer must be gp, bf, or both; shots must be positive")
    evaluator = JointEvaluator(scenario, policy, output_dir, **kwargs)
    budget_reached = False
    try:
        if optimizer in ("gp", "both"):
            evaluator.run_gp(shots)
        if optimizer in ("bf", "both"):
            evaluator.run_brute_force()
    except EvaluationBudgetReached:
        budget_reached = True
        LOG.info("Evaluation budget reached; repeat the command to resume")
    finally:
        summary = evaluator.summarize(optimizer, shots)
    summary["budget_reached"] = budget_reached
    atomic_json(evaluator.output_dir / "summary.json", summary)
    return summary


def add_search_arguments(parser):
    parser.add_argument("--gp-shots", type=int, default=100, help="Total BO proposals, including saved history")
    parser.add_argument("--gp-initial-points", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gp-cutoff-search", choices=("grid", "free"), default="grid",
                        help="Search the finite grid or explore every integer cutoff in the range")
    parser.add_argument("--cutoff-min", type=int, default=None,
                        help="Lower cutoff bound. In grid mode 0 adds a zero-cutoff probe")
    parser.add_argument("--cutoff-max", type=int, default=None)
    parser.add_argument("--cutoff-grid-points", type=int, default=9)
    parser.add_argument("--initial-horizon", type=int, default=0)
    parser.add_argument("--max-horizon", type=int, default=2**20)
    parser.add_argument("--coverage", type=float, default=0.999)
    parser.add_argument("--mean-rtol", type=float, default=0.002)
    parser.add_argument("--metric-atol", type=float, default=0.00002)
    parser.add_argument("--rate-rtol", type=float, default=0.005)
    parser.add_argument("--max-evaluations", type=int, default=None,
                        help="New/resumed protocol-cutoff evaluations this invocation; cache hits are free")
    parser.add_argument("--retry-errors", action="store_true")


def search_kwargs(args, scenario):
    generation_scale = 1 / float(np.min(scenario.p_gen))
    default_lower = max(1, round(0.5 * generation_scale))
    lower = args.cutoff_min if args.cutoff_min is not None else default_lower
    upper = args.cutoff_max if args.cutoff_max is not None else max(1, lower, round(32 * generation_scale))
    free_cutoff_bounds = None
    if args.gp_cutoff_search == "free":
        if upper < 1:
            raise ValueError("free search requires a positive maximum cutoff")
        free_cutoff_bounds = (max(1, args.cutoff_min or 1), upper)
        if args.cutoff_min is None:
            lower = min(lower, upper)
    if lower == 0:
        cutoffs = (0,) + (cutoff_grid(1, upper, args.cutoff_grid_points) if upper else ())
    else:
        cutoffs = cutoff_grid(lower, upper, args.cutoff_grid_points)
    return dict(
        shots=args.gp_shots, initial_points=args.gp_initial_points, seed=args.seed,
        cutoffs=cutoffs, free_cutoff_bounds=free_cutoff_bounds,
        max_horizon=args.max_horizon, max_evaluations=args.max_evaluations,
        retry_errors=args.retry_errors,
    )


def policy_from_args(args):
    return NumericalPolicy(
        initial_horizon=args.initial_horizon, coverage=args.coverage, mean_rtol=args.mean_rtol,
        metric_atol=args.metric_atol, rate_rtol=args.rate_rtol,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_search_arguments(parser)
    parser.add_argument("--nodes", type=int, default=5)
    parser.add_argument("--max-dists", type=int, default=1)
    parser.add_argument("--fidelity", type=float, default=0.964)
    parser.add_argument("--p-gen", type=float, nargs="+", default=[0.00092])
    parser.add_argument("--p-swap", type=float, default=0.85)
    parser.add_argument("--pauli-rates", type=float, nargs="+", default=[1 / 1_400_000] * 3,
                        help="One Gamma_X,Y,Z triple, or flattened per-node triples")
    parser.add_argument("--ad-rates", type=float, nargs="+", default=[0.0])
    parser.add_argument("--no-classical-communication", action="store_true")
    parser.add_argument("--optimizer", choices=("gp", "bf", "both"), default="gp")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    rates = np.asarray(args.pauli_rates)
    if rates.size == 3 * args.nodes:
        rates = rates.reshape(args.nodes, 3)
    scenario = Scenario(
        nodes=args.nodes, fidelity=args.fidelity,
        p_gen=args.p_gen[0] if len(args.p_gen) == 1 else tuple(args.p_gen), p_swap=args.p_swap,
        pauli_mode_decay_rates=tuple(rates.tolist()),
        amplitude_damping_rate=args.ad_rates[0] if len(args.ad_rates) == 1 else tuple(args.ad_rates),
        classical_communication=not args.no_classical_communication,
    )
    logging.basicConfig(level=logging.INFO)
    summary = run_search(scenario, policy_from_args(args), args.out_dir,
                         optimizer=args.optimizer, max_dists=args.max_dists,
                         **search_kwargs(args, scenario))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
