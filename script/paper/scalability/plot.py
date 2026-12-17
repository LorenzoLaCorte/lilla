"""Redraw computation_time.pdf from the saved chain-scaling timings."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, LogLocator

from script.paper import DATA, FIGURES

COLORS = {0.2: "#53566a", 0.5: "#a24a14", 0.9: "#007180"}
STYLES = {"Werner": ("o", "-"), "X-state": ("s", "--")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timings", nargs="?", type=Path, default=DATA / "scalability/computation_time.csv")
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    curves = defaultdict(list)
    with args.timings.open(newline="") as source:
        for row in csv.DictReader(source):
            key = (float(row["p_swap"]), row["backend"])
            curves[key].append((int(row["nodes"]), float(row["median_seconds"])))

    with plt.rc_context({
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.linewidth": 0.65,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
    }):
        fig, ax = plt.subplots(figsize=(3.5, 2.9))
        for (probability, backend), points in sorted(curves.items()):
            marker, linestyle = STYLES[backend]
            nodes, seconds = zip(*sorted(points))
            ax.loglog(
                nodes, seconds, color=COLORS[probability], marker=marker,
                linestyle=linestyle, linewidth=1.35, markersize=3.5,
            )

        ticks = sorted({nodes for points in curves.values() for nodes, _ in points})
        ax.set_xticks(ticks, labels=[str(nodes) for nodes in ticks])
        ax.yaxis.set_major_locator(LogLocator(base=10))
        ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set(xlabel="Number of nodes", ylabel="Median runtime (s)")
        ax.margins(x=0.05, y=0.06)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)

        probability_handles = [
            Line2D([], [], color=COLORS[probability], linewidth=1.35,
                   label=rf"$p_{{\mathrm{{swap}}}}={probability:g}$")
            for probability in sorted({probability for probability, _ in curves})
        ]
        backend_handles = [
            Line2D([], [], color="#263741", marker=marker, linestyle=style,
                   linewidth=1.35, markersize=3.5,
                   label="Werner" if backend == "Werner" else r"Real $X$")
            for backend, (marker, style) in STYLES.items()
        ]
        fig.legend(handles=probability_handles, loc="upper center",
                   bbox_to_anchor=(0.5, 1.0), ncols=3, frameon=False)
        fig.legend(handles=backend_handles, loc="upper center",
                   bbox_to_anchor=(0.5, 0.91), ncols=2, frameon=False)
        fig.subplots_adjust(left=0.18, right=0.98, bottom=0.16, top=0.79)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output_dir / "computation_time.pdf", metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
