"""Render one supplementary figure per hardware model from the matched effects tables."""
import argparse
import csv
import json
import logging
from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
import numpy as np

from script.paper import DATA, FIGURES
from script.paper.optimization.plot_policy_regimes import INK

RESOLVED = 1e-11  # Rates below this are comparable to the absolute convergence tolerance.
ROWS = (("R01", "DEJMPS removed"), ("R10", "Cutoff removed"))
ABSENT, ZERO, MISSING = "#ffffff", "#f3f3f3", "#c7cbd1"


def loss_label(loss):
    if loss < .1:
        return "<0.1%"
    return f"−{loss:.1f}%" if loss < 10 or 99.5 <= loss < 100 else f"−{loss:.0f}%"


def panel(axis, rows, key, memory, palette, norm, *, ions):
    x_key, fixed = ("memory_multiplier", "speed") if memory else ("speed", "memory_multiplier")
    cells = {(float(r["fidelity_in"]), float(r[x_key])): r for r in rows if float(r[fixed]) == 1}
    fidelities = sorted({f for f, _ in cells})
    multipliers = sorted({m for _, m in cells})
    for y, fidelity in enumerate(fidelities):
        for x, multiplier in enumerate(multipliers):
            r = cells[fidelity, multiplier]
            used = (any(op.startswith("d") for op in json.loads(r["best_protocol"]))
                    if key == "R01" else r["best_cutoff_bins"] != "none")
            face, hatch = ABSENT, ""
            if not r["R11"] or (used and not r[key]):
                face = MISSING
            elif float(r["R11"]) < RESOLVED:
                face, hatch = ZERO, ".."
            elif used:
                loss = 100*(1-float(r[key])/float(r["R11"]))
                face = palette(norm(loss))
                text = loss_label(loss)
                axis.text(x, y, text, ha="center", va="center", zorder=3,
                          fontsize=6.2 if len(text) > 5 else 7,
                          bbox=dict(boxstyle="round,pad=.06", fc="white", ec="none", alpha=.68))
            axis.add_patch(Rectangle((x-.5, y-.5), 1, 1, facecolor=face, edgecolor=INK, lw=.3, hatch=hatch))
    ticks = [1-f if ions else f for f in fidelities]
    axis.set(xlim=(-.5, len(multipliers)-.5), ylim=(-.5, len(fidelities)-.5),
             xticks=range(len(multipliers)), xticklabels=[f"{v:g}×" for v in multipliers],
             yticks=range(len(fidelities)), yticklabels=[f"{v:g}" for v in ticks] if memory else [])
    if memory:
        axis.set_ylabel(r"Source excitation probability $\alpha$" if ions else "Elementary Bell fidelity")
    return len(multipliers)


def plot(rows, path, *, ions):
    palette = LinearSegmentedColormap.from_list("loss", mpl.colormaps["YlGnBu"](np.linspace(.14, .65, 200)))
    norm = Normalize(0, 100)
    widths = [len({float(r[k]) for r in rows}) for k in ("memory_multiplier", "speed")]
    with mpl.rc_context({"font.size": 8, "pdf.fonttype": 42, "hatch.linewidth": .45}):
        figure = Figure(figsize=(6, 6.6), layout="constrained")
        grid = figure.add_gridspec(4, 2, height_ratios=[14, 14, 1, 1.8], width_ratios=widths)
        for i, (key, title) in enumerate(ROWS):
            for j, memory in enumerate((True, False)):
                axis = figure.add_subplot(grid[i, j])
                panel(axis, rows, key, memory, palette, norm, ions=ions)
                axis.set_title(f"{'abcd'[2*i+j]}   {title}", fontsize=9, loc="left")
                if i:
                    axis.set_xlabel(("Memory lifetime" if memory else "Generation probability")+" multiplier")
        quantity = "negativity per second" if ions else "secret-key rate"
        figure.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=palette), cax=figure.add_subplot(grid[2, :]),
                        orientation="horizontal", label=f"Share of the {quantity} lost (%)")
        handles = [Patch(facecolor=ABSENT, edgecolor=INK, label="Not used by the best protocol")]
        if any(r["R11"] and float(r["R11"]) < RESOLVED for r in rows):
            handles.append(Patch(facecolor=ZERO, edgecolor=INK, hatch="..", label="Zero or unresolved score"))
        if any(not r[k] for r in rows for k in ("R11", "R01", "R10")):
            handles.append(Patch(facecolor=MISSING, label="No converged score"))
        legend = figure.add_subplot(grid[3, :])
        legend.axis("off")
        legend.legend(handles=handles, loc="center", ncols=len(handles), frameon=False, fontsize=7)
        figure.savefig(path, metadata={"CreationDate": None})


def render(source, directory):
    """Read the effects tables in `source` and write one PDF per hardware model to `directory`."""
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("metropolitan", "ion-calibrated"):
        with (source/f"{name}-effects.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        ions = name == "ion-calibrated"
        path = directory/f"{'ion' if ions else name}-matched-removals.pdf"
        plot(rows, path, ions=ions)
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA/"optimization/final/matched")
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    render(args.source, args.output_dir)
