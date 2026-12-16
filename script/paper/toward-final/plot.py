"""Rebuild publication plots from the two-horizon checks and resolution tables."""
import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
from matplotlib.figure import Figure

from script.paper import RUNS
from script.paper.plot_policy_regimes import plot, uses_distillation
from src.scripts.run_interplay import write_csv
from .compare import driver, rows


def label(point):
    return f"F{point.fidelity:g}-speed{point.speed}-memory{point.memory_multiplier:g}"


def policies(root, output, name, checks, comparison):
    ions = name == "ion-calibrated"
    prefix = "ion" if ions else name
    original = root/"toward-resolution"/"coverage-99"/name
    points = {label(p): p for p in driver.grid(name)}
    data = output/f"{prefix}-strategy-comparisons.csv"
    # The existing figure driver merges follow-up rows with each panel.
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for axis, subdir in (("memory", "memory"), ("rate", "")):
            target = folder/subdir
            target.mkdir(exist_ok=True)
            (target/"sweep.csv").symlink_to((original/subdir/"sweep.csv").resolve())
            extra = []
            for row in checks:
                p = points[row["folder"]]
                if (axis == "memory" and p.speed != 1) or (axis == "rate" and p.memory_multiplier != 1):
                    continue
                metric = comparison[row["folder"]]["metric"]
                extra.append(dict(sweep_axis=axis, fidelity_in=p.fidelity, speed=p.speed,
                                  memory_multiplier=p.memory_multiplier, storage=True, bin_ms=p.bin_ms,
                                  schedule="distill" if uses_distillation(row) else "swap",
                                  status="complete", protocol=row["protocol"], cutoff_bins=row["cutoff_bins"],
                                  **{metric: row["rate"]}))
            write_csv(target/"followup.csv", extra)
        plot(output/f"{prefix}-policy-regimes.pdf", folder, "trapped-ion" if ions else name,
             "negativity" if ions else "skr", comparisons=data,
             cutoff_audit=None if ions else original/"matched-cutoff-candidates.csv")
    seen = set()
    for row in rows(data):
        multiplier = int(float(row["multiplier"]))
        memory = row["sweep_axis"] == "memory"
        point = driver.Point(float(row["fidelity"]), 1 if memory else multiplier,
                             memory_multiplier=multiplier if memory else 1)
        expected = comparison[label(point)]
        if (float(row["best_score"]) != float(expected["pooled"])
                or row["displayed_strategy"] != expected["pooled_class"]):
            raise ValueError(f"Mismatch at {point}")
        seen.add((row["sweep_axis"], label(point)))
    if len(seen) != len(points) + 8:
        raise ValueError("Incomplete panels")


def reference(root, output, checks, comparison):
    source = root/"toward-resolution/coverage-99/ion-calibrated/memory/sweep.csv"
    old = [r for r in rows(source) if r["status"] == "complete" and float(r["memory_multiplier"]) == 1]
    records = []
    for p in driver.grid("ion-calibrated"):
        if p.speed != 1 or p.memory_multiplier != 1:
            continue
        cell = comparison[label(p)]
        prior = float(cell["paper"])
        best = float(cell["pooled"])
        before = next(r for r in old if float(r["fidelity_in"]) == p.fidelity
                      and float(r["negativity_per_second"]) == prior)
        after = before if prior == best else next(r for r in checks if r["folder"] == label(p)
                                                  and float(r["rate"]) == best)
        records.append(dict(alpha=round(1-p.fidelity, 2), original=prior, pooled=best,
                            original_seconds=before["mean_seconds"] if prior else None,
                            pooled_seconds=after["mean_seconds"] if best else None))
    records.sort(key=lambda r: r["alpha"])
    write_csv(output/"ion-reference.csv", records)
    with mpl.rc_context({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False}):
        fig = Figure(figsize=(6.5, 3.15), layout="constrained")
        for i, ax in enumerate(fig.subplots(1, 2)):
            ax.set_title(("a   Negativity per second", "b   Mean delivery time")[i], loc="left", fontsize=9)
            ax.set_yscale("log")
            ax.set_xticks(range(8), [f"{r['alpha']:.2f}" for r in records])
            ax.set_xlim(-.5, 7.5)
            ax.set_xlabel(r"Source excitation probability $\alpha$")
            ax.set_ylabel(("Negativity rate ($\\mathrm{s}^{-1}$)", "Time (s)")[i])
            ax.grid(axis="y", color="#dce3e7", linewidth=.5)
            for field, offset, marker, colour, title in [
                    ("original", -.105, "o", "#995021", "Original search"),
                    ("pooled", .105, "s", "#006a83", "Pooled search")]:
                key = field + ("_seconds" if i else "")
                ax.scatter([x+offset for x, r in enumerate(records) if r[key]],
                           [float(r[key]) for r in records if r[key]], s=19, marker=marker,
                           edgecolors=colour, facecolors="white" if field=="original" else colour,
                           label=title, zorder=3)
            if i:
                for x, text in [(5, "53,000 years"), (6, "17 billion years")]:
                    ax.annotate(text, (x+.105, float(records[x]["pooled_seconds"])),
                                xytext=(-7, 0), textcoords="offset points", ha="right", va="center",
                                color="#006a83", fontsize=7)
            else:
                ax.legend(loc="lower left", frameon=False, fontsize=7)
        fig.savefig(output/"ion-reference.pdf", metadata={"CreationDate": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=RUNS/"sws02-20261215")
    root = parser.parse_args().snapshot
    logging.disable(logging.INFO)
    folder = root/"toward-final"
    output = folder/"figures"
    output.mkdir(exist_ok=True)
    for name in driver.NAMES:
        checks = [r for r in rows(folder/"checks.csv") if r["study"] == name and r["status"] == "complete"]
        comparison = {r["folder"]: r for r in rows(folder/"comparison.csv") if r["study"] == name}
        policies(root, output, name, checks, comparison)
        if name == "ion-calibrated":
            reference(root, output, checks, comparison)


if __name__ == "__main__":
    main()
