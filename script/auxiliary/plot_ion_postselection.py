"""Plot the complete swap-only search at 10% excitation."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure

from script.paper import DATA, FIGURES

TREES = {
    ("s0", "s1", "s2"): "B → C → D",
    ("s0", "s2", "s1"): "B, D → C",
    ("s1", "s0", "s2"): "C → B → D",
    ("s1", "s2", "s0"): "C → D → B",
    ("s2", "s1", "s0"): "D → C → B",
}
CUTOFFS = range(15, 56, 5)
ALL = "all_corrected"
PHI = "phi_pair"
BLUE = "#216987"
INK = "#202a32"


def read_rates(source):
    rates = {}
    with source.open() as stream:
        for row in csv.DictReader(stream):
            tree = tuple(json.loads(row["tree"]))
            schedule = tuple(row[k] for k in "BCD")
            cutoff = int(row["cutoff_ms"]) if row["cutoff_ms"] else None
            key = tree, schedule, cutoff
            if key in rates or row["status"] != "complete" or float(row["alpha"]) != 0.1:
                raise ValueError(f"Invalid postselection comparison at {key}")
            rates[key] = 1e7 * float(row["negativity_per_second"])
    schedules = product((ALL, PHI, "psi_pair"), repeat=3)
    if rates.keys() != set(product(TREES, schedules, (*CUTOFFS, None))):
        raise ValueError("Expected all 1,350 tree, schedule and cutoff combinations")
    return rates


def plot(source, destination):
    rates = read_rates(source)
    unit = r"Negativity rate ($10^{-7}$ s$^{-1}$)"
    with mpl.rc_context({"font.size": 8, "pdf.fonttype": 42, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig = Figure(figsize=(7, 2.57), layout="constrained")
        left, right = fig.subplots(1, 2, width_ratios=[1.32, 1])
        for counts, label, color, marker in [
            ((3,), "Three sites", BLUE, "o"),
            ((2,), "Two sites", "#a24a14", "^"),
            ((0, 1), "Zero or one", "#525b66", "s"),
        ]:
            values = [max(rate for (_, policy, c), rate in rates.items()
                          if c == cutoff and 3 - policy.count(ALL) in counts)
                      for cutoff in CUTOFFS]
            left.plot(CUTOFFS, values, label=label, lw=1.4, marker=marker,
                      color=color, ms=4, markerfacecolor="white" if marker == "s" else color)
        left.set_title("a   Best rate by number of postselecting sites", loc="left", weight="bold", size=8)
        left.set(xticks=list(CUTOFFS), xlabel="Global cutoff (ms)", ylabel=unit, ylim=(-.35, 6.8))
        left.axvline(30, color="#65717c", lw=.7, ls="--", zorder=0)
        left.legend(frameon=False, fontsize=7, loc="upper right", handlelength=1.5)
        right.set_title(r"b   $\Phi^\pm$ at all sites, 30 ms", loc="left", weight="bold", size=8)
        by_tree = sorted((rates[t, (PHI,) * 3, 30], label) for t, label in TREES.items())
        for i, (rate, label) in enumerate(by_tree):
            right.plot(rate, i, "o", ms=5, color=BLUE)
            right.annotate(f"{rate:.3f}", (rate, i), xytext=(6, 0), textcoords="offset points",
                           va="center", fontsize=7.5)
        right.set(yticks=range(5), yticklabels=[label for _, label in by_tree],
                  xlabel=unit, xlim=(5, 6.62), ylim=(-.5, 4.5), xticks=[5, 5.5, 6, 6.5])
        for ax, axis in ((left, "y"), (right, "x")):
            ax.set_axisbelow(True)
            ax.grid(axis=axis, color="#dbe1e5", lw=.55)
            ax.tick_params(length=2.5, labelsize=7.5)
        fig.savefig(destination, metadata={"CreationDate": None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA / "optimization/search-300/ion-calibrated/swap-only.csv")
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot(args.source, args.output_dir / "ion-postselection.pdf")
