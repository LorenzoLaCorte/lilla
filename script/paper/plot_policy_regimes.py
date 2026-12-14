"""Regenerate the paper's policy heatmaps from saved sweep CSVs."""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
import numpy as np

from src.scripts.run_interplay import Study, grid_cells, metric_specs, read_sweep, select_winner, write_csv

from . import FIGURES, REFERENCE

HATCHES = ("..", "", chr(92) * 2, "//", "xx")
REGIMES = ("Zero score", "Swaps", "Swaps + cutoff", "Swaps + DEJMPS", "Swaps + DEJMPS + cutoff")
INK = "#263741"
TIE_TOLERANCE = 0.001


def uses_distillation(row):
    return any(step.startswith("d") for step in json.loads(row["protocol"]))


def interventions(row):
    return uses_distillation(row), row["cutoff_bins"] != "none"


def display_policy(rows, winner, metric):
    """Prefer fewer interventions within the plotting tolerance of the best score."""
    best = winner[metric]
    eligible = (row for row in rows
                if row["status"] == "complete" and row[metric] >= (1 - TIE_TOLERANCE) * best)
    return min(eligible, key=lambda row: (sum(interventions(row)), -row[metric]))


def write_strategy_comparisons(path, panels, winners, metric, *, alpha_axis):
    rows = []
    for name, cells, panel in zip(("memory", "rate"), panels, winners):
        for (fidelity, multiplier), cell in sorted(cells.items()):
            best = panel[fidelity, multiplier]
            row = dict(sweep_axis=name, multiplier=multiplier, fidelity=fidelity, metric=metric)
            if alpha_axis:
                row["alpha"] = round(1 - fidelity, 12)
            for label, strategy in zip(("swaps", "cutoff", "dejmps", "both"),
                                       ((False, False), (False, True), (True, False), (True, True))):
                candidates = [r for r in cell if interventions(r) == strategy]
                winner = select_winner(candidates, metric, prefer_no_cutoff=False)
                row[f"{label}_score"] = winner[metric] if winner is not None else None
                row[f"{label}_protocol"] = winner["protocol"] if winner is not None else None
                row[f"{label}_cutoff_bins"] = winner["cutoff_bins"] if winner is not None else None
            if best is not None:
                row["best_score"] = best[metric]
                shown = display_policy(cell, best, metric)
                distilled, cutoff = interventions(shown)
                row["displayed_strategy"] = REGIMES[1 + 2 * distilled + cutoff] if best[metric] > 0 else REGIMES[0]
            rows.append(row)
    write_csv(path, rows)


def gain_label(score, baseline):
    if baseline is None:
        return "—"
    if baseline == 0:
        return "†"
    gain = 100 * (score - baseline) / baseline
    return f"+{gain:.1f}%" if gain < 10 else f"+{gain:.0f}%"


def render_panel(axis, cells, winners, metric, palette, norm, letter, memory, *, alpha_axis):
    fidelities = sorted({fidelity for fidelity, _ in cells})
    multipliers = sorted({multiplier for _, multiplier in cells})
    for y, fidelity in enumerate(fidelities):
        for x, multiplier in enumerate(multipliers):
            point = fidelity, multiplier
            winner = winners[point]
            regime = 0
            face = "#f3f3f3" if winner is not None else "#c7cbd1"
            if winner is not None and winner[metric] > 0:
                shown = display_policy(cells[point], winner, metric)
                distilled, cutoff = interventions(shown)
                regime = 1 + 2 * distilled + cutoff
                face = palette(norm(winner[metric]))
                if distilled or cutoff:
                    baseline = max((row[metric] for row in cells[point]
                                    if row["status"] == "complete" and row["cutoff_bins"] == "none"
                                    and not uses_distillation(row)),
                                   default=None)
                    label = gain_label(winner[metric], baseline)
                    axis.text(x, y, label, ha="center", va="center",
                              fontsize=6.2 if len(label) > 6 else 7, zorder=3,
                              bbox=dict(boxstyle="round,pad=.06", fc="white", ec="none", alpha=.68))
            axis.add_patch(Rectangle((x - .5, y - .5), 1, 1, facecolor=face, edgecolor=INK,
                                     lw=.3, hatch=HATCHES[regime] if winner is not None else ""))
    heading = "Fixed generation probability" if memory else "Fixed memory lifetimes"
    axis.set_title(f"{letter}   {heading}", fontsize=9, loc="left")
    source_ticks = [1 - fidelity if alpha_axis else fidelity for fidelity in fidelities]
    axis.set(xlim=(-.5, len(multipliers) - .5), ylim=(-.5, len(fidelities) - .5),
             xticks=range(len(multipliers)), xticklabels=[f"{v:g}×" for v in multipliers],
             yticks=range(len(fidelities)), yticklabels=[f"{value:g}" for value in source_ticks] if memory else [],
             xlabel=("Memory lifetime" if memory else "Generation probability") + " multiplier")
    if memory:
        axis.set_ylabel(r"Source excitation probability $\alpha$" if alpha_axis else "Elementary Bell fidelity")


def plot(path, directory, hardware, objective, *, cutoff_audit=None, comparisons=None):
    rate = Study(hardware, directory, search="bayesian", objective=objective)
    memory = replace(rate, axis="memory")
    _, metric, colorbar_label = metric_specs(rate)[0]
    if objective == "skr":
        colorbar_label = "BBM92 secret-key rate (bits/s)"
    if objective == "negativity":
        colorbar_label = r"Negativity of the average delivered state per second ($\mathrm{s}^{-1}$)"
    memory_rows = read_sweep(directory / "memory/sweep.csv", memory)
    rate_rows = read_sweep(directory / "sweep.csv", rate)
    for rows, study, followup in (
        (memory_rows, memory, directory / "memory/followup.csv"),
        (rate_rows, rate, directory / "followup.csv"),
    ):
        if followup.is_file():
            rows.extend(read_sweep(followup, study))
    if cutoff_audit is not None:
        audit_rows = read_sweep(cutoff_audit, memory)
        memory_rows.extend(audit_rows)
        # At 1× the two panels describe the same hardware and candidate pool.
        rate_rows.extend(row for row in audit_rows if row["memory_multiplier"] == 1)
    panels = [grid_cells(memory, memory_rows), grid_cells(rate, rate_rows)]
    winners = [{point: select_winner(rows, metric, prefer_no_cutoff=False)
                for point, rows in cells.items()} for cells in panels]
    alpha_axis = "alpha" in memory_rows[0]
    if comparisons is not None:
        write_strategy_comparisons(comparisons, panels, winners, metric, alpha_axis=alpha_axis)
    positive = [winner[metric] for panel in winners for winner in panel.values()
                if winner is not None and winner[metric] > 0]
    low = math.floor(math.log10(min(positive)))
    high = max(low + 1, math.ceil(math.log10(max(positive))))
    norm = LogNorm(10.0**low, 10.0**high)
    palette = LinearSegmentedColormap.from_list("rates", mpl.colormaps["YlGnBu"](np.linspace(.14, .65, 200)))

    with mpl.rc_context({"font.size": 8, "pdf.fonttype": 42, "hatch.linewidth": .45}):
        figure = Figure(figsize=(6, 3.84), layout="constrained")
        widths = [len({multiplier for _, multiplier in panel}) for panel in panels]
        grid = figure.add_gridspec(3, 2, height_ratios=[14, 1, 2.6], width_ratios=widths)
        for index, (cells, panel) in enumerate(zip(panels, winners)):
            render_panel(figure.add_subplot(grid[0, index]), cells, panel, metric, palette, norm,
                         "ab"[index], memory=index == 0, alpha_axis=alpha_axis)
        figure.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=palette),
                        cax=figure.add_subplot(grid[1, :]), orientation="horizontal", label=colorbar_label)
        handles = [Patch(facecolor="#b8e2d6" if index else "#f3f3f3", edgecolor=INK, hatch=hatch, label=label)
                   for index, (hatch, label) in enumerate(zip(HATCHES, REGIMES))]
        if any(winner is None for panel in winners for winner in panel.values()):
            handles.append(Patch(facecolor="#c7cbd1", label="No converged score"))
        legend = figure.add_subplot(grid[2, :])
        legend.axis("off")
        legend.legend(handles=handles, loc="center", ncols=len(handles), frameon=False,
                      fontsize=7, columnspacing=1)
        figure.savefig(path, metadata={"CreationDate": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ion-sweep", type=Path, default=REFERENCE / "ion-calibrated")
    parser.add_argument("--metropolitan-sweep", type=Path, default=REFERENCE / "metropolitan")
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot(args.output_dir / "ion-policy-regimes.pdf", args.ion_sweep, "trapped-ion", "negativity",
         comparisons=args.output_dir / "ion-strategy-comparisons.csv")
    plot(args.output_dir / "metropolitan-policy-regimes.pdf", args.metropolitan_sweep, "metropolitan", "skr",
         cutoff_audit=args.metropolitan_sweep / "matched-cutoff-candidates.csv",
         comparisons=args.output_dir / "metropolitan-strategy-comparisons.csv")


if __name__ == "__main__":
    main()
