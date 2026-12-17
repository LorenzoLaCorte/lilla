"""Ablate the two mechanisms in each exact rate winner, without reoptimizing."""
import argparse
import csv
import fcntl
import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from script.paper import DATA, RUNS
from src.optimization.gp_asymmetric_x_state import metrics_converged
from src.scripts.run_interplay import summarize_record, write_csv
from .run import NAMES, grid
from .search import study_for
from .validation import CAP, COVERAGE

SOURCE = DATA / "optimization" / "final"


def variants(winner):
    tree = tuple(json.loads(winner["best_protocol"]))
    swaps = tuple(op for op in tree if op.startswith("s"))
    bins = winner["best_cutoff_bins"]
    cutoff = None if bins == "none" else int(bins)
    return {"R00": (swaps, None), "R10": (tree, None),
            "R01": (swaps, cutoff), "R11": (tree, cutoff)}


def effects(rates):
    def difference(a, b):
        return None if a is None or b is None else a-b
    d = difference(rates["R11"], rates["R01"])
    c = difference(rates["R11"], rates["R10"])
    return dict(delta_D=d, delta_C=c,
                interaction=difference(d, difference(rates["R10"], rates["R00"])))


def check(record, policy):
    if record["status"] != "complete":
        return
    prev, last = record["attempts"][-2:]
    a, b = prev["metrics"], last["metrics"]
    if (prev["horizon"]*2 != last["horizon"] or last["horizon"] > CAP
            or b != record["metrics"] or not metrics_converged(a, b, policy)
            or any(not all(map(math.isfinite, m.values())) or m["mean_time"] <= 0
                   or not COVERAGE <= m["coverage"] <= 1+1e-8 for m in (a, b))):
        raise ValueError(f"Invalid convergence record {record['task_id']}")


def evaluate(job):
    name, point, winner, source, output, config = job
    relative = Path(name)/winner["folder"]
    folder = output/"checkpoints"/relative
    study = study_for(name, folder, config["shots"], CAP)
    run = study.evaluator(point, folder, coverage=COVERAGE, seed=config["seed"])
    cache, rows, rates = {}, [], {}
    for label, key in variants(winner).items():
        if key not in cache:
            task = run.task_id(*key)
            path = source/relative/"validation"/"evaluations"/f"{task}.json"
            if path.exists():
                record = json.loads(path.read_text())
                origin = "final"
            else:
                record = run.evaluate(*key)
                origin = "matched"
                run.input_distribution.cache_clear()
            if (record["task_id"] != task or record["fingerprint"] != run.fingerprint
                    or (tuple(record["protocol"]), record["cutoff"]) != key):
                raise ValueError(f"Checkpoint mismatch for {relative} {label}")
            check(record, run.policy)
            row = summarize_record(study, point, record, "distill" if len(key[0]) > 3 else "swap")
            row.update(task=task, origin=origin, previous_coverage=None)
            if record["status"] == "complete":
                row["previous_coverage"] = record["attempts"][-2]["metrics"]["coverage"]
            cache[key] = row
        rows.append(dict(cache[key], variant=label, folder=winner["folder"]))
        rates[label] = cache[key].get(winner["metric"])
    if rates["R11"] is None or not math.isclose(rates["R11"], float(winner["best_score"]), rel_tol=1e-8):
        raise ValueError(f"Winner mismatch at {relative}")
    summary = {k: winner[k] for k in ("folder", "fidelity_in", "speed", "memory_multiplier",
                                      "metric", "best_protocol", "best_cutoff_bins")}
    summary.update(alpha=winner.get("alpha", ""), **rates, **effects(rates))
    return name, rows, summary


def jobs(source, output):
    config = json.loads((source/"screening.json").read_text())
    if config["validation_cap"] != CAP or config["validation_coverage"] != COVERAGE:
        raise ValueError("Source validation policy differs from the final study")
    for name in NAMES:
        with (source/name/"index.csv").open() as stream:
            winners = list(csv.DictReader(stream))
        points = list(grid(name))
        if len(winners) != len(points):
            raise ValueError(f"Incomplete grid for {name}")
        by_folder = {w["folder"]: w for w in winners}
        for p in points:
            w = by_folder[f"F{p.fidelity:g}-speed{p.speed}-memory{p.memory_multiplier:g}"]
            yield name, p, w, source, output, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=RUNS/"matched")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with (output/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tasks = list(jobs(args.source, output))
        tables = {name: ([], []) for name in NAMES}
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for i, (name, rows, summary) in enumerate(pool.map(evaluate, tasks), 1):
                tables[name][0].extend(rows)
                tables[name][1].append(summary)
                if i % 10 == 0 or i == len(tasks):
                    print(f"{i}/{len(tasks)} settings", flush=True)
        unresolved = 0
        for name, (rows, summaries) in tables.items():
            write_csv(output/f"{name}-variants.csv", rows)
            write_csv(output/f"{name}-effects.csv", summaries)
            unique = {r["task"]: r for r in rows}
            missing = sum(r["status"] != "complete" for r in unique.values())
            unresolved += missing
            print(name, len(unique), "unique evaluations,", sum(r["origin"] == "matched"
                  for r in unique.values()), "outside archive,", missing, "unresolved")
        from .plot_matched import render
        render(output, output/"figures")
        if unresolved:
            raise SystemExit("Unresolved variants marked in plots. Inspect variants CSV.")


if __name__ == "__main__":
    main()
