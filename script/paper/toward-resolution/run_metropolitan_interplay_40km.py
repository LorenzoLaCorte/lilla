"""Replay the two optimistic grids and cutoff refinements."""
from dataclasses import replace

from src.optimization.gp_asymmetric_x_state import NumericalPolicy, cutoff_grid
from src.scripts.run_interplay import KeyRateEvaluator, Study
from src.scripts.run_metropolitan_scaling import metropolitan_scenario
from .finite import FiniteInputs
from .replay import replay


class ExtendedKeyRate(FiniteInputs, KeyRateEvaluator):
    pass


class Metropolitan40kmStudy(Study):
    def reference(self, bin_ms=5):
        return metropolitan_scenario(4, revised_hardware=True)

    def evaluator(self, point, directory, nodes=5, *, coverage=.99):
        reference = self.reference()
        scale = point.memory_multiplier
        scenario = replace(
            reference, nodes=nodes, fidelity=point.fidelity,
            p_gen=reference.p_gen * point.speed,
            amplitude_damping_rate=reference.amplitude_damping_rate / scale,
            pauli_mode_decay_rates=tuple(rate / scale for rate in reference.pauli_mode_decay_rates),
        )
        cutoffs = reference_cutoffs(reference.p_gen)
        return ExtendedKeyRate(
            scenario, NumericalPolicy(coverage=coverage, initial_horizon=16384), directory, max_dists=self.max_dists,
            cutoffs=cutoffs, max_horizon=self.max_horizon, retry_errors=True,
            free_cutoff_bounds=(1, cutoffs[-1]),
        )


def reference_cutoffs(p_gen):
    # Retain the same bounds relative to the mean heralding wait.
    return cutoff_grid(round(0.5 / p_gen), round(32 / p_gen), 9)


if __name__ == "__main__":
    replay("metropolitan", Metropolitan40kmStudy, objective="skr")
