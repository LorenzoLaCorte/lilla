"""Five-node real-X experiments: joint protocol/cutoff BO and enumeration.

    python -m src.scripts.gp_x_state --smoke
    python -m src.scripts.gp_x_state --preset validation
    python -m src.scripts.gp_x_state --preset five-node --dry-run

Execution is sequential. Repeating a command resumes its checkpoints. Smoke
and validation use faster generation hardware; five-node retains the original
five-node gp_bell settings and adds matched Pauli/AD and one-poor-node cases.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import fnmatch
import json
import logging
from pathlib import Path

from src.optimization.gp_asymmetric_x_state import (
    ROOT, Scenario, add_search_arguments, atomic_json, policy_from_args,
    run_search, search_kwargs,
)


@dataclass(frozen=True)
class Case:
    label: str
    group: str
    scenario: Scenario
    max_dists: int = 1
    optimizer: str = "gp"


def local_pauli_rates(depolarizing, dephasing):
    """Map gp_bell's whole-link rates to two equal endpoint-memory rates.

    Link XX/YY decay at depolarizing+dephasing; ZZ decays at depolarizing.
    The real-X input rates are per-qubit Pauli-mode decay rates, not jump rates.
    """
    return ((depolarizing + dephasing) / 2,) * 2 + (depolarizing / 2,)


def noise_cases(base: Scenario, *, smoke=False):
    scale = 0.0002 if smoke else 1 / 1_400_000
    isotropic = (scale,) * 3
    anisotropic = (0.8 * scale, 1.3 * scale, 0.9 * scale)
    pure_pauli = replace(base, pauli_mode_decay_rates=isotropic, amplitude_damping_rate=0.0)
    anisotropic_pauli = replace(pure_pauli, pauli_mode_decay_rates=anisotropic)
    combined = replace(anisotropic_pauli, amplitude_damping_rate=2 * scale)
    node_pauli = [anisotropic] * 5
    node_pauli[2] = tuple(4 * rate for rate in anisotropic)
    node_ad = [2 * scale] * 5
    node_ad[2] *= 4
    return [
        Case("homogeneous_isotropic_pauli", "noise", pure_pauli),
        Case("homogeneous_anisotropic_pauli", "noise", anisotropic_pauli),
        Case("homogeneous_pauli_ad", "noise", combined),
        Case("node2_stronger_pauli", "noise", replace(
            combined, pauli_mode_decay_rates=tuple(node_pauli))),
        Case("node2_stronger_ad", "noise", replace(
            combined, amplitude_damping_rate=tuple(node_ad))),
    ]


def five_node_cases():
    # Source fidelities are explicit F_0, following the five-node gp_bell
    # entries (whose labels sometimes say w0 despite containing Bell weights).
    # The two/three/eleven-node A/B/D scenarios are deliberately out of scope.
    rate_c = 1 / 1_400_000
    base = Scenario(pauli_mode_decay_rates=local_pauli_rates(rate_c, rate_c))
    cases = [
        Case("qcnc_C_beta1_compare", "qcnc", base, 1, "both"),
        Case("qcnc_C_beta2_gp", "qcnc", base, 2),
    ]
    for fidelity in (0.94, 0.955, 0.97, 0.985):
        source = replace(base, fidelity=fidelity)
        label = str(fidelity).replace(".", "p")
        cases.extend([
            Case(f"fidelity_{label}_beta0_bf", "fidelity", source, 0, "bf"),
            Case(f"fidelity_{label}_beta3_gp", "fidelity", source, 3),
        ])
    # The two-dimensional depolarizing/dephasing sweep noted in gp_bell.py.
    rates = {"A": 1 / 360_000, "B": 1 / 720_000,
             "C": rate_c, "D": 1 / 3_600_000}
    for dep_name, dep_rate in rates.items():
        for phase_name, phase_rate in rates.items():
            scenario = replace(base, fidelity=0.97,
                               pauli_mode_decay_rates=local_pauli_rates(dep_rate, phase_rate))
            label = f"noise_grid_d{dep_name}z{phase_name}"
            cases.extend([
                Case(f"{label}_beta0_bf", "noise-grid", scenario, 0, "bf"),
                Case(f"{label}_beta3_gp", "noise-grid", scenario, 3),
            ])
    for label, dep_rate, phase_rate in (
        ("high_depolarized", 0.00000357, 0.0),
        ("high_dephased", 0.0, 0.00000357),
        ("high_depol_and_deph", 0.00000357, 0.00000357),
    ):
        cases.append(Case(label, "large-noise", replace(
            base, fidelity=0.97,
            pauli_mode_decay_rates=local_pauli_rates(dep_rate, phase_rate)), 2))
    cases.extend(noise_cases(base))
    return cases


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_search_arguments(parser)
    parser.set_defaults(gp_shots=None, gp_initial_points=None, cutoff_grid_points=None,
                        max_horizon=None)
    parser.add_argument("--preset", choices=("smoke", "validation", "five-node"))
    parser.add_argument("--smoke", action="store_true", help="Alias for --preset smoke")
    parser.add_argument("--group", action="append",
                        choices=("qcnc", "fidelity", "noise-grid", "large-noise", "noise"))
    parser.add_argument("--case", action="append", help="Select case labels with shell-style patterns")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Print/write the experiment plan only")
    args = parser.parse_args(argv)
    if args.smoke and args.preset not in (None, "smoke"):
        parser.error("--smoke conflicts with the selected preset")
    preset = "smoke" if args.smoke else args.preset
    if preset is None:
        parser.error("select --smoke or --preset {validation,five-node}")
    if args.max_evaluations is not None and args.max_evaluations < 0:
        parser.error("--max-evaluations must be nonnegative")
    if preset == "smoke":
        cases = noise_cases(Scenario(p_gen=0.3, p_swap=0.9), smoke=True)
    elif preset == "validation":
        # All 640 five-node protocols with beta=1, each at two finite cutoffs
        # and without a cutoff: 1,920 candidates. GP and BF share the evaluator.
        cases = [Case("five_node_beta1_compare", "qcnc", Scenario(
            p_gen=0.5, p_swap=0.95, fidelity=0.964,
            pauli_mode_decay_rates=(0.001, 0.0014, 0.0008),
            amplitude_damping_rate=0.002,
        ), 1, "both")]
    else:
        cases = five_node_cases()
    if args.group:
        cases = [case for case in cases if case.group in args.group]
    if args.case:
        cases = [case for case in cases if any(fnmatch.fnmatchcase(case.label, pattern)
                                             for pattern in args.case)]
    if not cases:
        parser.error("no cases match the selection")
    if args.gp_shots is None:
        args.gp_shots = 4 if preset == "smoke" else 24 if preset == "validation" else 100
    if args.gp_initial_points is None:
        args.gp_initial_points = 2 if preset == "smoke" else 8 if preset == "validation" else 20
    if args.cutoff_grid_points is None:
        args.cutoff_grid_points = 3 if preset == "smoke" else 2 if preset == "validation" else 9
    if args.max_horizon is None:
        args.max_horizon = 32768 if preset in ("smoke", "validation") else 2**20
    if preset in ("smoke", "validation"):
        if args.cutoff_min is None:
            args.cutoff_min = 8 if preset == "smoke" else 16
        if args.cutoff_max is None:
            args.cutoff_max = 128 if preset == "smoke" else 64
        if args.initial_horizon == 0:
            args.initial_horizon = 128
    policy = policy_from_args(args)
    policy.validate()
    output_name = f"{preset}-free" if args.gp_cutoff_search == "free" else preset
    output = args.out_dir or ROOT / "results" / "x_state_gp" / output_name
    plan = []
    for case in cases:
        case.scenario.parameters()  # validate physics even for --dry-run
        options = search_kwargs(args, case.scenario)
        plan.append(dict(
            label=case.label, group=case.group, nodes=case.scenario.nodes,
            fidelity=case.scenario.fidelity, parameters=case.scenario.parameters(),
            classical_communication=case.scenario.classical_communication,
            max_dists=case.max_dists, optimizer=case.optimizer,
            **options,
        ))
    atomic_json(output / "plan.json", dict(preset=preset, cases=plan))
    print(f"{preset}: {len(cases)} five-node cases; results in {output}", flush=True)
    if args.dry_run:
        for row in plan:
            mode = f"grid={row['cutoffs']}"
            if row["free_cutoff_bounds"] is not None and row["optimizer"] != "bf":
                lo, hi = row["free_cutoff_bounds"]
                mode = f"GP: initial cutoff 0, then [{lo}, {hi}] integer bins"
                if row["optimizer"] == "both":
                    mode += f"; BF grid={row['cutoffs']}"
            print(f"  {row['label']}: {row['optimizer']} beta={row['max_dists']} "
                  f"F0={row['fidelity']} {mode} + no-cutoff")
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary_path = output / "summary.json"
    summaries = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    remaining = args.max_evaluations
    for case in cases:
        if remaining is not None and remaining <= 0:
            break
        options = search_kwargs(args, case.scenario)
        options["max_evaluations"] = remaining
        case_dir = output / case.label
        case_dir.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(case_dir / "run.log")
        logging.getLogger().addHandler(handler)
        try:
            summary = run_search(
                case.scenario, policy, case_dir, optimizer=case.optimizer,
                max_dists=case.max_dists, **options,
            )
        finally:
            logging.getLogger().removeHandler(handler)
            handler.close()
        summaries[case.label] = summary
        if remaining is not None:
            remaining -= summary["new_evaluations"]
        atomic_json(output / "summary.json", summaries)
        best = summary["gp"]["best"] if case.optimizer != "bf" else summary["brute_force"]["best"]
        print(f"{case.label}: new={summary['new_evaluations']}, "
              f"best_rate={None if best is None else best['key_rate']}", flush=True)


if __name__ == "__main__":
    main()
