"""Why the swapping direction matters (Supplementary Table S2).

All five swap trees at 10% excitation, accepting only the Phi outcomes at every
swap with a 30-ms cutoff. Five models are compared: the original source, the
source error reversed to |10>, correction noise applied to either endpoint with
equal probability, memories without the population shift, and the last two
changes together.
"""
import argparse
import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path

from src.optimization.gp_asymmetric_x_state import NumericalPolicy
from src.scripts import gp_trapped_ion_negativity as terminal
from src.scripts.run_interplay import write_csv

from script.paper import DATA, RUNS
from script.paper.postselection.measured import MeasuredSource, measured_source
from script.paper.postselection.run import PrefixRepeater, StageAStarEvaluator
from script.paper.postselection.stage_a import POINT
from src.core.pauli_adc.state import RealXState

OUTPUT = RUNS / "postselection-direction"
ARCHIVE = DATA / "postselection/direction.csv"
SCHEDULE = ("phi_pair",) * 3
CUTOFF = 6  # 30 ms in 5-ms bins
CORRECTION_FIDELITY = 0.95
TREES = {"DCB": ("s2", "s1", "s0"), "CDB": ("s1", "s2", "s0"), "Balanced": ("s0", "s2", "s1"),
         "CBD": ("s1", "s0", "s2"), "BCD": ("s0", "s1", "s2")}
# name: (reversed source error, symmetric correction noise, population shift)
MODELS = {
    "Original error (|01>)": (False, False, True),
    "Reversed error (|10>)": (True, False, True),
    "Symmetric correction noise": (False, True, True),
    "No population shift": (False, False, False),
    "Both changes": (False, True, False),
}


@dataclass(frozen=True)
class DirectionSource(MeasuredSource):
    reversed_error: bool = False
    symmetric_correction: bool = False

    def parameters(self):
        params = super().parameters()
        if self.reversed_error:
            # |10> instead of |01> exchanges the two local Z moments.
            params["real_x_coordinates"] = [[c[0], c[2], c[1], *c[3:]] for c in params["real_x_coordinates"]]
        # The correction noise is applied by `correct` below at every swap.
        return dict(params, swap_bell_fidelity=1.0, correction_fidelity=CORRECTION_FIDELITY,
                    reversed_error=self.reversed_error, symmetric_correction=self.symmetric_correction)


def correct(states, params):
    """Depolarize the corrected right qubit, or either endpoint with equal probability."""
    factor = (4 * params["correction_fidelity"] - 1) / 3
    states[..., [3, 4, 5]] *= factor
    if params["symmetric_correction"]:
        states[..., [1, 2]] *= (1 + factor) / 2
    else:
        states[..., 1] *= factor


class DirectionRepeater(PrefixRepeater):
    def compute_unit(self, parameters, *args, **kwargs):
        pmf, states = super().compute_unit(parameters, *args, **kwargs)
        correct(states, parameters)
        return pmf, states


class DirectionEvaluator(StageAStarEvaluator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.simulator = DirectionRepeater(state_type=RealXState, efficient=True, use_fft=True,
                                           classical_communication=True)

    def evaluate_metrics(self, params):
        # The final swap is evaluated outside the repeater. Apply the same
        # correction noise to its average output before the metrics are taken.
        pooled = terminal.pooled_metrics

        def corrected(average, mean, coverage):
            correct(average, params)
            return pooled(average, mean, coverage)

        terminal.pooled_metrics = corrected
        try:
            return super().evaluate_metrics(params)
        finally:
            terminal.pooled_metrics = pooled


def source(reversed_error, symmetric_correction, population_shift):
    base = measured_source(POINT, SCHEDULE)
    fields = dict(vars(base), reversed_error=reversed_error, symmetric_correction=symmetric_correction)
    scenario = DirectionSource(**fields)
    if population_shift:
        return scenario
    # Pauli twirl of the memory channel: same decay of every coordinate, no drift towards |0>.
    x, y, z = scenario.pauli_mode_decay_rates
    k = scenario.amplitude_damping_rate
    return replace(scenario, amplitude_damping_rate=0, pauli_mode_decay_rates=(x + k / 2, y + k / 2, z + k))


def run(output, horizon):
    rows = []
    for index, (model, flags) in enumerate(MODELS.items()):
        scenario = source(*flags)
        evaluator = DirectionEvaluator(scenario, NumericalPolicy(), output / "checkpoints" / f"model-{index}",
                                       max_dists=0, cutoffs=(CUTOFF,), max_horizon=horizon, retry_errors=True)
        try:
            for name, tree in TREES.items():
                record = evaluator.evaluate(tree, CUTOFF)
                row = dict(model=model, order=name, tree=json.dumps(tree), cutoff_ms=5 * CUTOFF,
                           status=record["status"], horizon=record.get("horizon"))
                if record["status"] == "complete":
                    m = record["metrics"]
                    row.update(negativity_per_second=m["negativity_per_second"], negativity=m["negativity"],
                               mean_seconds=m["mean_time"] * scenario.bin_seconds, fidelity=m["fidelity"])
                rows.append(row)
        finally:
            evaluator.input_distribution.cache_clear()
    return rows


def table(rows):
    print(f"{'Negativity per second (1e-7 /s)':<30}" + "".join(f"{name:>10}" for name in TREES))
    for model in MODELS:
        values = [float(r["negativity_per_second"]) for r in rows if r["model"] == model]
        best = max(values)
        print(f"{model:<30}" + "".join(f"{1e7 * v:>9.3f}{'*' if v == best else ' '}" for v in values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--max-horizon", type=int, default=2**20)
    parser.add_argument("--from-archive", action="store_true", help="print the table from the archived results")
    args = parser.parse_args()
    if args.from_archive:
        import csv
        with ARCHIVE.open() as stream:
            table(list(csv.DictReader(stream)))
        return
    logging.disable(logging.WARNING)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = run(args.output_dir, args.max_horizon)
    write_csv(args.output_dir / "direction.csv", rows)
    if any(r["status"] != "complete" for r in rows):
        raise SystemExit("Unresolved evaluations. Inspect direction.csv.")
    table(rows)


if __name__ == "__main__":
    main()
