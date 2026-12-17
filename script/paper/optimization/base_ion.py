"""Run the original 40-km ion Bayesian sweeps at the measured 10% reference."""

import argparse
from dataclasses import dataclass, replace
import logging
from pathlib import Path

from src.optimization.gp_asymmetric_x_state import NO_CUTOFF, atomic_json
from src.scripts.gp_trapped_ion import (
    LIU_SINGLE_PHOTON_PROVENANCE, LiuSinglePhotonScenario, liu_single_photon_reference,
)
from src.scripts.run_interplay import Study, grid_cells, read_sweep, run_study, stage_trace, write_csv

from script.paper import RUNS

OUTPUT = RUNS / "ion-measured-reference-10pct"
ALPHAS = tuple(percent / 100 for percent in range(1, 16, 2))
MULTIPLIERS = (1, 4, 16, 64, 256)
REFERENCE_ALPHA = 0.10
REFERENCE_RATE = 1.309
REFERENCE_FIDELITY = 0.8511
SOURCE_VISIBILITY = (REFERENCE_FIDELITY - 0.25) / (1 - REFERENCE_ALPHA - 0.25)


class CalibratedLiuSource(LiuSinglePhotonScenario):
    def parameters(self):
        params = super().parameters()
        # Hold the residual isotropic noise fixed while sweeping excitation.
        params["real_x_coordinates"] = [
            [state[0], *(SOURCE_VISIBILITY * value for value in state[1:])]
            for state in params["real_x_coordinates"]
        ]
        return dict(params, source_visibility=SOURCE_VISIBILITY,
                    fresh_bell_fidelity=0.25 + SOURCE_VISIBILITY * (self.fidelity - 0.25))


@dataclass(frozen=True)
class CalibratedIonStudy(Study):
    def reference(self, bin_ms=5):
        source = liu_single_photon_reference(bin_ms / 1000)
        return CalibratedLiuSource(**dict(vars(source), fidelity=1 - REFERENCE_ALPHA,
                                          p_gen=REFERENCE_RATE * source.bin_seconds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--gp-shots", type=int, default=300,
                        help="total Bayesian proposals per hardware point, including saved proposals")
    parser.add_argument("--max-horizon", type=int, default=2**18, help="input horizon cap in 5-ms bins")
    parser.add_argument("--plan", action="store_true", help="print the configuration without evaluating schedules")
    parser.add_argument("--rate-only", action="store_true", help="resume generation sweep after the lifetime sweep")
    args = parser.parse_args()
    if args.gp_shots < 1:
        parser.error("gp-shots must be positive")
    if args.workers < 1 or not 2 <= args.max_horizon < NO_CUTOFF:
        parser.error("require at least one worker and a valid horizon cap")
    logging.getLogger().setLevel(logging.WARNING)

    output = args.output_dir.resolve()
    study = CalibratedIonStudy(
        hardware="trapped-ion", checkpoints=output / "checkpoints",
        search="bayesian", objective="negativity", shots=args.gp_shots, max_dists=1,
        max_horizon=args.max_horizon, liu_single_photon=True,
    )
    reference = study.reference()
    params = reference.parameters()
    dt = params["bin_seconds"]
    p_gen = reference.p_gen
    rate_multipliers = tuple(m for m in MULTIPLIERS if p_gen * m <= 1)
    print(f"{reference.nodes - 1} spans of 10 km; bin={dt:g} s; p_gen={p_gen:g}; "
          f"mean heralding wait={dt / p_gen:.4f} s; p_swap={reference.p_swap:g}; "
          f"Bell-label accuracy={params['swap_bell_fidelity']:g}", flush=True)
    print(f"alpha: {ALPHAS}; lifetime multipliers: {MULTIPLIERS}; generation multipliers: {rate_multipliers}")
    print(f"Reference fresh Bell fidelity: {params['fresh_bell_fidelity']:.4f}", flush=True)
    print(f"{study.shots} Bayesian proposals per hardware point", flush=True)
    print(f"Stage trace: alpha={params['source_alpha']:g} at reference hardware", flush=True)
    print(f"Output: {output}", flush=True)
    if args.plan:
        return

    atomic_json(output / "experiment.json", dict(
        provenance=dict(LIU_SINGLE_PHOTON_PROVENANCE,
                        herald_rate_excitation=REFERENCE_ALPHA,
                        reference_herald_rate_per_second=REFERENCE_RATE,
                        reference_fresh_fidelity=REFERENCE_FIDELITY),
        reference_parameters=params, alpha_grid=ALPHAS, memory_multipliers=MULTIPLIERS,
        generation_multipliers=rate_multipliers, alpha_and_rate_independent=True,
        elementary_span_km=10, max_input_horizon_bins=args.max_horizon,
        search_proposals_per_point=study.shots, objective=study.objective,
    ))
    fidelities = tuple(1 - alpha for alpha in reversed(ALPHAS))
    if args.rate_only:
        memory_summary = output / "memory/winners.csv"
        memory_rows = read_sweep(output / "memory/sweep.csv", replace(study, axis="memory"))
        if (not memory_summary.is_file() or len(grid_cells(replace(study, axis="memory"), memory_rows)) !=
                len(fidelities) * len(MULTIPLIERS) or
                any(int(row["gp_proposals"]) != study.shots for row in memory_rows)):
            parser.error("rate-only requires a complete lifetime sweep at the requested proposal count")
    else:
        run_study(replace(study, axis="memory"), output / "memory", fidelities, MULTIPLIERS,
                  args.workers, main_grid_only=True, plot_results=False)
    run_study(study, output, fidelities, rate_multipliers,
              args.workers, main_grid_only=True, plot_results=False)
    write_csv(output / "stage-trace.csv", stage_trace(study))


if __name__ == "__main__":
    main()
