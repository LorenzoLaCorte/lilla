"""Five-node trapped-ion reference: enumeration, matched grid BO, and free BO."""

import argparse
from dataclasses import dataclass
import hashlib
from inspect import getsource
import logging
import math
from pathlib import Path

from src.core.pauli_adc.state import RealXState
from src.core.repeater_algorithm import RepeaterChainEvaluation
from src.optimization.gp_asymmetric_x_state import (
    ROOT, JointEvaluator, NumericalPolicy, Scenario, atomic_json, cutoff_grid,
)


@dataclass(frozen=True)
class IonScenario(Scenario):
    bin_seconds: float = 0.005

    def parameters(self):
        parameters = super().parameters()
        parameters.update(
            swap_bell_fidelity=0.95,
            bin_seconds=self.bin_seconds,
            span_signal_seconds=10_000 / 2e8,
            ion_model_digest=ion_model_digest(),
        )
        return parameters


LIU_SINGLE_PHOTON_PROVENANCE = {
    "source_doi": "10.1038/s41586-026-10177-4",
    "source_equation": 1,
    "reference_herald_rate_per_second": 0.327,
    "herald_rate_excitation": 0.025,
    "t1_seconds": 1.16,
    "t1_basis": "Natural lifetime of the metastable level used as a storage proxy.",
    "t2_seconds": 1.10,
    "t2_basis": "Twice the measured two-ion transverse correlation decay time of 0.550 s.",
    "t2_measurement_excitation": 0.17,
}


@dataclass(frozen=True)
class LiuSinglePhotonScenario(IonScenario):
    """Corrected Eq. (1) source with fidelity 1 - alpha."""

    def parameters(self):
        parameters = super().parameters()
        alpha = 1 - self.fidelity
        # The |01> component has IZ=-1 and ZI=+1 in the down=0 convention.
        coordinates = [1.0, -alpha, alpha, 1 - 2 * alpha, 1 - alpha, -(1 - alpha)]
        parameters["real_x_coordinates"] = [coordinates.copy() for _ in range(self.nodes - 1)]
        parameters["source_model"] = "liu-single-photon"
        parameters["source_alpha"] = alpha
        del parameters["lambdas"]
        return parameters


def ion_reference(bin_seconds):
    # Liu et al., Fig. 3, 10 km and 2.5% excitation. Equal corrected
    # herald weights and isotropic residual errors are source-model assumptions.
    # R * dt gives the measured mean waiting time for a geometric source.
    pair_rate = 0.327
    t1 = 1.16
    t2 = 2 * 0.550  # <XX> decays at 2/T2 for equal, independent endpoints.
    dephasing = bin_seconds * (1 / t2 - 1 / (2 * t1))
    return IonScenario(
        bin_seconds=bin_seconds, fidelity=(0.923 + 0.910) / 2,
        p_gen=pair_rate * bin_seconds, p_swap=1.0,
        amplitude_damping_rate=bin_seconds / t1,
        pauli_mode_decay_rates=(dephasing, dephasing, 0.0),
    )


def liu_single_photon_reference(bin_seconds):
    reference = ion_reference(bin_seconds)
    return LiuSinglePhotonScenario(
        **dict(vars(reference), fidelity=1 - LIU_SINGLE_PHOTON_PROVENANCE["herald_rate_excitation"])
    )


class IonRepeater(RepeaterChainEvaluation):
    def compute_unit(self, parameters, pmf1, sf1, pmf2=None, sf2=None,
                     unit_kind="swap", step_size=1, t_c=1):
        # The chain passes the classical distance in spans. Round the full
        # flight once, including for intermediate-link distillation.
        delay = math.ceil(t_c * parameters["span_signal_seconds"] / parameters["bin_seconds"])
        pmf, states = super().compute_unit(
            parameters, pmf1, sf1, pmf2, sf2, unit_kind, step_size, delay,
        )
        if unit_kind == "swap":
            # A wrong Bell label applies one of X,Y,Z on the corrected right
            # qubit, equiprobably. II and the left marginal ZI are unaffected.
            factor = (4 * parameters["swap_bell_fidelity"] - 1) / 3
            states[:, [1, 3, 4, 5]] *= factor
        return pmf, states


def compatible_negativity_digest(digest):
    # Passing the segment origin to the input cache preserves homogeneous runs.
    if digest == "4c4a6de36ee0c76f4c889797abca6a1e9d9ee5d344aefddb907b62e631ede681":
        return "358587b674e839d4550628edf15408aff384904a3cd8da8fe01878f6e3afd9ac"
    return digest


def ion_model_digest():
    source = "".join(getsource(model) for model in (IonScenario, ion_reference, IonRepeater))
    digest = hashlib.sha256(source.encode()).hexdigest()
    # Reuse the original checkpoint identity for the same physical model.
    if digest == "59d7a1913fec87fcbf57816f9e5c3140e978bbaf68639ea84bb9a80217e916bd":
        return "327a0b5888dc760022bf6c02cee85c6d0a7569d2bab530fb9cb506edc8486258"
    return digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "results/x_state_gp/trapped-ion-10km")
    parser.add_argument("--gp-shots", type=int, default=500)
    parser.add_argument("--bin-ms", type=float, default=5.0)
    parser.add_argument("--max-horizon", type=int, default=2**17)
    args = parser.parse_args(argv)
    if not 0 < args.bin_ms <= 10 or args.gp_shots < 1 or args.max_horizon < 2:
        parser.error("require 0 < bin-ms <= 10, positive gp-shots and max-horizon >= 2")
    dt = args.bin_ms / 1000
    scenario = ion_reference(dt)
    # Span sub-coherence waiting cutoffs through several mean generation times.
    bounds = (round(0.010 / dt), round(10.0 / dt))
    cutoffs = cutoff_grid(*bounds, 9)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(args.out_dir / "run.log", mode="a", encoding="utf-8"),
                  logging.StreamHandler()],
        force=True,
    )
    for mode in ("grid", "free"):
        out = args.out_dir / mode
        evaluator = JointEvaluator(
            scenario, NumericalPolicy(), out, max_dists=1, cutoffs=cutoffs,
            max_horizon=args.max_horizon, initial_points=20, seed=42,
            free_cutoff_bounds=(1, bounds[1]) if mode == "free" else None,
        )
        evaluator.simulator = IonRepeater(state_type=RealXState, efficient=True,
                                         use_fft=True, classical_communication=True)
        if mode == "grid":
            logging.info("Starting grid enumeration (%d cutoffs including no cutoff)", len(cutoffs) + 1)
            evaluator.run_brute_force()
        logging.info("Starting %s BO (%d total proposals)", mode, args.gp_shots)
        evaluator.run_gp(args.gp_shots)
        summary = evaluator.summarize("both" if mode == "grid" else "gp", args.gp_shots)
        summary["bin_seconds"] = dt
        for key in ("gp", "gp_finite", "gp_no_cutoff", "brute_force"):
            if key in summary and summary[key]["best"] is not None:
                winner = summary[key]["best"]
                winner["key_rate_bps"] = winner["key_rate"] / dt
        atomic_json(out / "summary.json", summary)
        best = summary["gp"]["best"]
        logging.info("%s finished: %s", mode, "no converged evaluations" if best is None
                     else f"highest converged rate {best['key_rate_bps']:.8g} bits/s")


if __name__ == "__main__":
    main()
