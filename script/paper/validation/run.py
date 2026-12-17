"""Regenerate the Methods validation figure."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from src.core.pauli_adc import RealXState
from src.core.repeater_algorithm import RepeaterChainEvaluation
from src.tests.pauli_adc.test_dense_oracle_integration import (
    _apply_independent_sequential_noise,
    _dense_distillation,
    _dense_swap,
    _dense_to_correlators,
)

from script.paper import FIGURES

GENERATION = (0.48, 0.34)
SWAP_SUCCESS = 0.78
PAULI_RATES = np.array([[0.028, 0.032, 0.040], [0.018, 0.027, 0.030],
                        [0.036, 0.042, 0.025]])
DAMPING_RATES = (0.027, 0.043, 0.068)
SOURCE_STATES = (
    np.array([[0.48, 0, 0, 0.40], [0, 0.03, 0.015, 0],
              [0, 0.015, 0.07, 0], [0.40, 0, 0, 0.42]]),
    np.array([[0.43, 0, 0, 0.38], [0, 0.07, -0.015, 0],
              [0, -0.015, 0.04, 0], [0.38, 0, 0, 0.46]]),
)
CUTOFF = 5
SWAP_DELAY = 1
DISTILL_DELAY = 2
HORIZON = 256
PLOT_END = 90
TRIALS = 250_000
SEED = 18742


def store(state, nodes, duration):
    left, right = nodes
    return _apply_independent_sequential_noise(
        state, PAULI_RATES[left], DAMPING_RATES[left],
        PAULI_RATES[right], DAMPING_RATES[right], duration,
    )


def dense_distillation_table():
    """Tabulate the unnormalised circuit output for each admitted history.

    Each swapped input's state depends only on the signed gap in the successful
    swap attempt. The third index labels the signed gap between the two swaps.
    All indices are offset by CUTOFF so that zero gap lies in the centre.
    """
    gaps = range(-CUTOFF, CUTOFF + 1)
    swaps = []
    for gap in gaps:
        left = store(SOURCE_STATES[0], (0, 1), SWAP_DELAY + max(-gap, 0))
        right = store(SOURCE_STATES[1], (1, 2), SWAP_DELAY + max(gap, 0))
        swaps.append(_dense_swap(left, right, "all_corrected"))
    stored_swaps = [[store(state, (0, 2), DISTILL_DELAY + extra)
                     for extra in range(CUTOFF + 1)] for state in swaps]

    table = np.empty((len(gaps), len(gaps), len(gaps), 6))
    for kept, auxiliary, gap_index in np.ndindex(table.shape[:-1]):
        gap = gaps[gap_index]
        accepted = _dense_distillation(stored_swaps[kept][max(-gap, 0)],
                                       stored_swaps[auxiliary][max(gap, 0)],
                                       "dejmps")
        table[kept, auxiliary, gap_index] = _dense_to_correlators(accepted)
    return table


def attempt_timing(left, right, signalling_delay):
    gap = left - right
    admitted = np.abs(gap) <= CUTOFF
    elapsed = np.minimum(np.maximum(left, right), np.minimum(left, right) + CUTOFF)
    return gap, admitted, elapsed + signalling_delay


def sample_swaps(rng, count):
    elapsed = np.zeros(count, dtype=int)
    output_gaps = np.empty(count, dtype=int)
    active = np.arange(count)
    while active.size:
        left = rng.geometric(GENERATION[0], active.size)
        right = rng.geometric(GENERATION[1], active.size)
        gap, admitted, duration = attempt_timing(left, right, SWAP_DELAY)
        elapsed[active] += duration
        success = admitted & (rng.random(active.size) < SWAP_SUCCESS)
        output_gaps[active[success]] = gap[success]
        active = active[~success]
    return elapsed, output_gaps


def sample_deliveries(rng, circuit_table):
    elapsed = np.zeros(TRIALS, dtype=int)
    moments = np.empty((TRIALS, 6))
    active = np.arange(TRIALS)
    while active.size:
        left, kept_gap = sample_swaps(rng, active.size)
        right, auxiliary_gap = sample_swaps(rng, active.size)
        gap, admitted, duration = attempt_timing(left, right, DISTILL_DELAY)
        elapsed[active] += duration
        accepted = circuit_table[kept_gap[admitted] + CUTOFF,
                                 auxiliary_gap[admitted] + CUTOFF,
                                 gap[admitted] + CUTOFF]
        success_probabilities = accepted[:, 0]
        took_branch = rng.random(len(accepted)) < success_probabilities
        success = admitted.copy()
        success[admitted] = took_branch
        moments[active[success]] = accepted[took_branch] / success_probabilities[took_branch, None]
        active = active[~success]
    return elapsed, moments


def deterministic_output(efficient):
    evaluator = RepeaterChainEvaluation(
        state_type=RealXState, efficient=efficient, use_fft=efficient,
        classical_communication=True,
    )
    pmf, coordinates = evaluator.asymmetric_heterogeneous_protocol({
        "protocol": ("s0", "d1"),
        "state": [RealXState(matrix=state) for state in SOURCE_STATES],
        "p_gen": GENERATION,
        "p_swap": SWAP_SUCCESS,
        "bell_outcomes": "all_corrected",
        "distillation_strategy": "dejmps",
        "cutoff": CUTOFF,
        "t_trunc": HORIZON,
        "pauli_mode_decay_rates": PAULI_RATES,
        "amplitude_damping_rate": DAMPING_RATES,
    }, number_of_segments=2)
    return pmf[:, None] * coordinates


def sample_statistics(elapsed, moments):
    counts = np.bincount(elapsed, minlength=HORIZON)[:HORIZON]
    delivery = counts / TRIALS
    means = [delivery]
    errors = [np.sqrt(delivery * (1 - delivery) / (TRIALS - 1))]
    for index in (4, 3):  # XX, ZZ
        values = (1 - moments[:, index]) / 2
        first = np.bincount(elapsed, weights=values, minlength=HORIZON)[:HORIZON]
        second = np.bincount(elapsed, weights=values**2, minlength=HORIZON)[:HORIZON]
        observed = counts > 0
        mean = np.divide(first, counts, out=np.full(HORIZON, np.nan), where=observed)
        variance = np.divide(second, counts, out=np.full(HORIZON, np.nan), where=observed) - mean**2
        error = np.sqrt(np.divide(np.maximum(variance, 0), counts - 1,
                                  out=np.full(HORIZON, np.nan), where=counts > 1))
        means.append(mean)
        errors.append(error)
    return np.array(means).T, np.array(errors).T


def plot(exact, means, errors, output):
    bins = np.arange(1, PLOT_END + 1)
    shown = bins[::3]
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "axes.linewidth": 0.65,
                         "legend.fontsize": 7.5, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(3.45, 3.35))
        for ax, series in zip(axes, (((0, "#263741", None),),
                                     ((1, "#a24a14", r"$e_X$"), (2, "#007180", r"$e_Z$")))):
            for index, color, label in series:
                ax.plot(bins, exact[bins, index], color=color, linewidth=1.15, label=label)
                observed = shown[np.isfinite(errors[shown, index])]
                ax.errorbar(observed, means[observed, index], yerr=1.96 * errors[observed, index],
                            fmt="o", color=color, markersize=2.4, markerfacecolor="white",
                            markeredgewidth=0.65, elinewidth=0.6, zorder=3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.2)
        axes[0].set_ylim(bottom=0)
        axes[0].set_ylabel("Delivery probability")
        axes[1].set_ylabel("Basis error probability")
        axes[1].set(xlabel="Delivery time (bins)", xlim=(1, PLOT_END))
        axes[1].legend(loc="center right", frameon=False)
        for ax, label in zip(axes, ("a", "b")):
            ax.text(0, 1.03, label, transform=ax.transAxes, fontweight="bold", va="bottom")
        fig.legend(handles=[Line2D([], [], color="#263741", label="Deterministic"),
                            Line2D([], [], color="#263741", marker="o", markersize=3,
                                   markerfacecolor="white", linestyle="none", label="Monte Carlo")],
                   loc="upper center", ncols=2, frameon=False)
        fig.subplots_adjust(left=0.23, right=0.97, bottom=0.13, top=0.89, hspace=0.25)
        fig.savefig(output, metadata={"CreationDate": None})
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    exact = deterministic_output(efficient=True)
    direct = deterministic_output(efficient=False)
    print(f"Maximum direct-sum difference (all bins and coordinates): {np.max(np.abs(exact - direct)):.3g}")
    elapsed, moments = sample_deliveries(np.random.default_rng(SEED), dense_distillation_table())
    means, errors = sample_statistics(elapsed, moments)
    print(f"Retained delivery probability: deterministic {exact[:, 0].sum():.6f}, "
          f"Monte Carlo {means[:, 0].sum():.6f}")
    # The earliest delivery needs one generation bin, then both heralding delays.
    first_delivery = 1 + SWAP_DELAY + DISTILL_DELAY
    delivery = exact[:, 0]
    valid = (np.arange(HORIZON) >= first_delivery) & (delivery > 0)
    conditional = np.divide(exact[:, [4, 3]], delivery[:, None],
                            out=np.full((HORIZON, 2), np.nan), where=valid[:, None])
    metrics = np.column_stack((delivery, (1 - conditional) / 2))
    print(f"Maximum per-bin delivery probability difference: {np.max(np.abs(delivery - means[:, 0])):.3g}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot(metrics, means, errors, args.output_dir / "validation.pdf")


if __name__ == "__main__":
    main()
