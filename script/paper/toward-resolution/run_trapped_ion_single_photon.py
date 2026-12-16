"""Replay the two calibrated ion panels at the measured 10% reference."""
from dataclasses import replace

from script.paper.run_trapped_ion_single_photon import CalibratedIonStudy
from src.optimization.gp_asymmetric_x_state import NumericalPolicy
from src.scripts.run_interplay import LiuSinglePhotonEvaluator
from .finite import FiniteInputs
from .replay import replay


class ExtendedIon(FiniteInputs, LiuSinglePhotonEvaluator):
    pass


class ResolutionStudy(CalibratedIonStudy):
    def evaluator(self, point, directory, *, coverage=.99):
        reference = self.reference(point.bin_ms)
        lifetime = point.memory_multiplier
        scenario = replace(reference, fidelity=point.fidelity, p_gen=reference.p_gen * point.speed,
                           amplitude_damping_rate=reference.amplitude_damping_rate / lifetime,
                           pauli_mode_decay_rates=tuple(rate / lifetime for rate in reference.pauli_mode_decay_rates))
        return ExtendedIon(
            scenario, NumericalPolicy(coverage=coverage, initial_horizon=16384), directory,
            cutoffs=(27, 100), max_horizon=self.max_horizon, max_dists=1,
            free_cutoff_bounds=(1, 2000), retry_errors=True,
        )


if __name__ == "__main__":
    replay("ion-calibrated", ResolutionStudy, objective="negativity")
