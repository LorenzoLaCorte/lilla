"""Check transferred DEJMPS trees and cutoff refinements at alpha=0.15."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import json
import logging
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from src.scripts.run_interplay import (
    DISTILL_SIX, SWAP, Point, Study, grid_cells, read_sweep, summarize_record, write_csv,
)
from src.utils.gp_utils import get_asym_protocol_space

from script.paper import DATA, RUNS


GRID = {
    "reference": (0, 4, 8, 16, 27, 54, 100, 180, 350, 700, 1300, 2000),
    "rate-4": (0, 2, 4, 8, 16, 27, 54, 100, 180, 350, 700, 2000),
    "rate-16": (0, 1, 2, 3, 4, 6, 8, 12, 16, 27, 54, 100, 350, 2000),
    "rate-64": (0, 1, 2, 4, 6, 8, 10, 12, 16, 20, 27, 40, 80, 2000),
    "rate-256": (0, 1, 2, 4, 8, 12, 16, 17, 24, 32, 48, 64, 128, 2000),
    "memory-4": (0, 8, 16, 27, 54, 100, 180, 350, 700, 1300, 2000),
    "memory-16": (0, 8, 16, 27, 40, 54, 70, 100, 160, 256, 400, 800, 1300, 2000),
    "memory-64": (0, 27, 54, 100, 180, 250, 350, 500, 750, 1000, 1320, 1600, 2000),
    "memory-256": (0, 54, 100, 250, 500, 750, 1000, 1320, 1600, 2000),
}
SOURCE_FIDELITY = 0.85
METRIC = "negativity_per_second"
TRANSFER_TREES = (
    DISTILL_SIX,
    ("d1", "s0", "d2", "d3", "s2", "d1", "d3", "s1"),
    ("d0", "d1", "s0", "s2", "d3", "s1"),
    ("d0", "d1", "s0", "d2", "d3", "s2", "d1", "d3", "s1", "d3"),
)
PLACEMENT_CUTOFFS = {"memory-16": (54, 160), "rate-16": (4, 6, 13)}
HORIZON_PROBES = {
    "memory-4": (SWAP, 8),
    "rate-4": (SWAP, 0),
    "memory-16": (("s0", "s2", "d1", "d3", "s1"), 160),
}
LONG_CUTOFFS = {
    "memory-256": (
        None, 700, 750, 800, 1000, 1200, 1500,
        *range(1600, 8001, 100), *range(8200, 12001, 200),
        13000, 14000, 16000, 20000, 24000, 30000, 40000,
        *range(5530, 5541),
    ),
}
MODES = {"audit": GRID, "placements": PLACEMENT_CUTOFFS,
         "horizon": HORIZON_PROBES, "long-cutoffs": LONG_CUTOFFS}


def protocol_rows(rows, distilled):
    return [row for row in rows if row["status"] == "complete"
            and any(step.startswith("d") for step in json.loads(row["protocol"])) == distilled]


def best_positive(rows, count):
    return sorted((row for row in rows if row[METRIC] > 0),
                  key=lambda row: row[METRIC], reverse=True)[:count]


def describe_winner(row, prefix):
    if row is None:
        return {}
    return {f"{prefix}_{column}": row[column]
            for column in (METRIC, "protocol", "cutoff_bins", "cutoff_ms",
                           "mean_seconds", "negativity", "key_rate_bps")}


def audit_point(job):
    name, point, axis, originals, checkpoints, output, mode = job
    logging.getLogger().setLevel(logging.ERROR)
    suffix = f"-memory{point.memory_multiplier}" if axis == "memory" else ""
    directory = output / name
    cache = directory / "checkpoint"
    if not cache.exists():
        source = checkpoints / f"F{point.fidelity}-x{point.speed}{suffix}-0.005s-storageTrue"
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as temporary:
            copied = copytree(source, Path(temporary) / "checkpoint")
            copied.rename(cache)
    study = Study("trapped-ion", cache.parent, search="bayesian", objective="negativity",
                  axis=axis, liu_single_photon=True, max_horizon=2**(19 if mode == "horizon" else 18))
    run = study.evaluator(point, cache)

    if mode == "horizon":
        tree, cutoff = HORIZON_PROBES[name]
        trees, cutoffs = (tree,), (cutoff,)
    elif mode == "long-cutoffs":
        trees, cutoffs = (DISTILL_SIX,), LONG_CUTOFFS[name]
    elif mode == "placements":
        # Include all balanced trees with one or two rounds and those within
        # one round of distilling all six non-root links or all seven links.
        trees = [tree for tree in get_asym_protocol_space(5, 1)
                 if tuple(step for step in tree if step.startswith("s")) == SWAP
                 and len(tree) in (4, 5, 8, 9, 10)]
        cutoffs = PLACEMENT_CUTOFFS[name]
    else:
        leaders = best_positive(protocol_rows(originals, distilled=True), 6)
        trees = dict.fromkeys((*get_asym_protocol_space(5, 0), *TRANSFER_TREES,
                              *(tuple(json.loads(row["protocol"])) for row in leaders)))
        cutoffs = sorted(set(GRID[name]) | {
            int(row["cutoff_bins"]) for row in best_positive(converged_rows(originals), 6)
            if row["cutoff_bins"] != "none"
        }) + [None]
    checked = {}

    def evaluate(tree, cutoff):
        task = tree, cutoff
        if task not in checked:
            record = run.evaluate(tree, cutoff)
            schedule = "distill" if any(step.startswith("d") for step in tree) else "swap"
            checked[task] = summarize_record(study, point, record, schedule)

    try:
        for cutoff in cutoffs:
            for tree in trees:
                evaluate(tree, cutoff)
        # Refine each positive leader of either class around its best grid cutoff.
        strategies = {"audit": (False, True), "placements": (True,)}
        for distilled in strategies.get(mode, ()):
            ranked = best_positive(protocol_rows(checked.values(), distilled), len(checked))
            finite_leaders = {}
            for row in ranked:
                if row["cutoff_bins"] != "none":
                    finite_leaders.setdefault(tuple(json.loads(row["protocol"])), row)
            for tree, row in list(finite_leaders.items())[:3]:
                center = int(row["cutoff_bins"])
                offsets = {-3, -2, -1, 1, 2, 3, *(
                    int(round(center * factor)) for factor in (-0.25, -0.12, 0.12, 0.25))}
                for cutoff in sorted({max(0, min(2000, center + offset)) for offset in offsets}):
                    evaluate(tree, cutoff)
    finally:
        run.input_distribution.cache_clear()

    def winner(rows, distilled=None):
        complete = converged_rows(rows) if distilled is None else protocol_rows(rows, distilled)
        return max(complete, key=lambda row: float(row[METRIC]), default=None)

    combined = [*originals, *checked.values()]
    finite = [row for row in combined if row["cutoff_bins"] != "none"]
    summary = dict(point=name, checked=len(checked),
                   checked_converged=len(converged_rows(checked.values())),
                   **describe_winner(winner(originals), "published"),
                   **describe_winner(winner(combined, False), "swap"),
                   **describe_winner(winner(combined, True), "distilled"),
                   **describe_winner(winner(finite, True), "combined"))
    write_csv(directory / "candidates.csv", list(checked.values()))
    write_csv(directory / "summary.csv", [summary])
    print(f"{name}: {summary['checked_converged']}/{len(checked)} converged", flush=True)
    return summary


def converged_rows(rows):
    return [row for row in rows if row["status"] == "complete"]


def export_followup(directory):
    """Collect the saved audits for the figure, keeping the best-resolved duplicate."""
    candidates = {"memory": {}, "rate": {}}
    def priority(row):
        return row["status"] == "complete", int(row["horizon"] or 0)

    for mode, points in MODES.items():
        for point in sorted(points):
            path = RUNS / f"ion-alpha-015-{mode}" / point / "candidates.csv"
            with path.open(newline="") as source:
                for row in csv.DictReader(source):
                    if row["hardware"] != "trapped-ion" or float(row["alpha"]) != 0.15:
                        raise ValueError(f"unexpected hardware or excitation in {path}")
                    row["candidate_source"] = f"followup-{mode}"
                    axes = ("memory", "rate") if point == "reference" else (row["sweep_axis"],)
                    key = tuple(row[k] for k in ("speed", "memory_multiplier", "protocol", "cutoff_bins"))
                    for axis in axes:
                        previous = candidates[axis].get(key)
                        if previous is None or priority(row) > priority(previous):
                            candidates[axis][key] = dict(row, sweep_axis=axis)

    for axis, path in (("memory", directory / "memory/followup.csv"),
                       ("rate", directory / "followup.csv")):
        rows = list(candidates[axis].values())
        fields = list(dict.fromkeys(key for row in rows for key in row))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoints", type=Path, default=RUNS / "ion-300shots/checkpoints")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--points", nargs="+", choices=GRID)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--placements", dest="mode", action="store_const", const="placements",
                      help="check additional DEJMPS placements at the two 16× transition points")
    mode.add_argument("--higher-horizon", dest="mode", action="store_const", const="horizon",
                      help="recheck the three candidates with positive but unresolved rates")
    mode.add_argument("--long-cutoffs", dest="mode", action="store_const", const="long-cutoffs",
                      help="check uniform cutoffs up to 200 s on the winning tree at 256× lifetimes")
    mode.add_argument("--export-followup", type=Path, metavar="ION_SWEEP_DIR",
                      help="export the saved audits to the figure's input directory")
    parser.set_defaults(mode="audit")
    args = parser.parse_args()
    if args.export_followup is not None:
        export_followup(args.export_followup)
        return
    if args.workers < 1:
        parser.error("workers must be positive")
    study = Study("trapped-ion", args.checkpoints, search="bayesian", objective="negativity")
    panels = {axis: grid_cells(panel, read_sweep(DATA / "optimization/search-300/ion" / filename, panel))
              for axis, filename in (("rate", "sweep.csv"), ("memory", "memory/sweep.csv"))
              for panel in (replace(study, axis=axis),)}
    cases = {}
    defaults = MODES[args.mode]
    if any(name not in defaults for name in args.points or ()):
        parser.error(f"points for this mode: {', '.join(defaults)}")
    output = args.output_dir or RUNS / f"ion-alpha-015-{args.mode}"
    for name in args.points or defaults:
        axis, multiplier = ("rate", 1) if name == "reference" else name.split("-")
        multiplier = int(multiplier)
        point = (Point(SOURCE_FIDELITY, multiplier) if axis == "rate"
                 else Point(SOURCE_FIDELITY, 1, memory_multiplier=float(multiplier)))
        rows = panels[axis][SOURCE_FIDELITY, multiplier]
        cases[name] = (name, point, axis, rows, args.checkpoints, output, args.mode)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        summaries = list(pool.map(audit_point, cases.values()))
    write_csv(output / "summary.csv", summaries)


if __name__ == "__main__":
    main()
