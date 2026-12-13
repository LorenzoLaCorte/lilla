"""Plot the archived joint protocol/cutoff searches for the Methods figure."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def trajectory(directory):
    history = json.loads((directory / "gp_history.json").read_text())
    scores = []
    for proposal in history:
        values = []
        for field in ("finite_task", "baseline_task"):
            record = json.loads((directory / "evaluations" / (proposal[field] + ".json")).read_text())
            if record["status"] == "complete":
                values.append(record["key_rate"])
        scores.append(max(values, default=0))
    return np.maximum.accumulate(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Directory containing archived x_state_gp runs")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.35), layout="constrained")
    cases = ("metropolitan-pilot/grid/metro_5km_f97_uniform", "validation/five_node_beta1_compare")
    for ax, case, title in zip(axes, cases, ("Swap only", "Swap and distillation")):
        directory = args.archive / case
        summary = json.loads((directory / "summary.json").read_text())
        assert summary["comparison"]["reference_complete"]
        optimum = summary["brute_force"]["best"]["key_rate"]
        rate = trajectory(directory) / optimum * 100
        ax.axhline(100, ls="--", color="0.45", lw=1)
        ax.step(np.arange(1, len(rate) + 1), rate, where="post", color="#007180")
        ax.set_title(title)
        ax.set_ylabel("Best rate (% of optimum)")
        ax.set_ylim(top=102)
    for name, label, color, style in (("free", "Log cutoff", "#007180", "-"),
                                      ("grid", "Cutoff grid", "#a24a14", "--")):
        rate = trajectory(args.archive / "metropolitan-500" / name / "metro_5km_f97_uniform")
        axes[2].step(np.arange(1, len(rate)+1), 1000*rate, where="post", color=color, ls=style, label=label)
    axes[2].set(title="Cutoff comparison", ylabel="Best rate (bits per 1,000 bins)")
    axes[2].legend(frameon=False, loc="lower right")
    for label, ax in zip("abc", axes):
        ax.set_xlabel("Bayesian proposals")
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(-0.12, 1.07, label, transform=ax.transAxes, fontweight="bold")
    fig.savefig(args.output, metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
