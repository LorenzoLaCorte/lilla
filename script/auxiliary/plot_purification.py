"""Generate purification-comparison.pdf with Python and Matplotlib.

The two inputs to a round are identical, independent Bell-diagonal pairs.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from script.paper import FIGURES


def parity_check(fidelity, same_group_error):
    """Return acceptance probability and conditional target fidelity."""
    same_group = fidelity + same_group_error
    accepted = same_group**2 + (1 - same_group)**2
    good = fidelity**2 + same_group_error**2
    return accepted, good / accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    fidelity = 0.75
    shares = [i / 100 for i in range(101)]
    error = 1 - fidelity
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.65), sharex=True)
    for label, weights, color, style in [
        ("DEJMPS", [error * x for x in shares], "#007180", "-"),
        ("Unrotated", [error * (1 - x) for x in shares], "#a24a14", "--"),
        ("Werner BBPSSW", [error / 3] * len(shares), "#53566a", ":"),
    ]:
        acceptance, kept_fidelity = zip(*(parity_check(fidelity, s) for s in weights))
        for axis, values in zip(axes, (kept_fidelity, acceptance)):
            axis.plot(shares, values, style, color=color, lw=1.8, label=label)

    axes[0].set_ylabel("Retained fidelity")
    axes[1].set_ylabel("Keep probability")
    axes[1].set_xlabel(r"Share of error weight on $\Psi^-$")
    axes[1].set_xticks([0, 0.25, 0.5, 0.75, 1])
    axes[1].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               ncol=3, fontsize=7.7, frameon=False, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0, 1, 0.93), pad=0.6)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_dir / "purification-comparison.pdf",
                metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
