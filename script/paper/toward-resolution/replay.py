"""Replay fixed candidates, preserving original rows, panel membership and proposal counts."""
import argparse
from collections import defaultdict, Counter
import csv
import json
import logging

from script.paper import REFERENCE, RUNS
from src.optimization.gp_asymmetric_x_state import NO_CUTOFF, atomic_json, metrics_converged
from src.scripts.run_interplay import Point, summarize_record, write_csv

FILES = {
    "heterogeneity": ("candidates.csv",),
    "metropolitan": ("memory/sweep.csv", "sweep.csv", "matched-cutoff-candidates.csv"),
    "ion-calibrated": ("memory/sweep.csv", "sweep.csv"),
}


def group(row):
    if "case" in row:
        return row["case"]
    return Point(float(row["fidelity_in"]), int(row["speed"]),
                 memory_multiplier=float(row["memory_multiplier"]))


def update(row, record, run, study):
    attempts = record["attempts"]
    if record["status"] == "complete":
        if len(attempts) < 2 or not metrics_converged(
                attempts[-2]["metrics"], attempts[-1]["metrics"], run.policy):
            raise ValueError("Invalid checkpoint convergence")
    row["previous_coverage"] = attempts[-2]["metrics"]["coverage"] if len(attempts) >= 2 else None
    if study:
        axis = row["sweep_axis"]
        row.update(summarize_record(study, group(row), record, row["schedule"]))
        row["sweep_axis"] = axis
    else:
        metrics = record.get("metrics", {})
        row.update(status=record["status"], horizon=record.get("horizon"),
                   error=record.get("error"), coverage=metrics.get("coverage"))
        if record["status"] == "complete":
            row.update(skr_bps=record["key_rate_bps"],
                       mean_delivery_seconds=metrics["mean_time"] * run.scenario.bin_seconds,
                       **{k: metrics[k] for k in ("secret_fraction", "fidelity", "e_x", "e_z")})


def export(output, tables):
    counts = {}
    for name, rows in tables.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_csv(path.with_suffix(".tmp"), rows)
        path.with_suffix(".tmp").replace(path)
        counts[name] = dict(Counter(row["status"] for row in rows))
    if "candidates.csv" in tables:
        cases = defaultdict(list)
        for row in tables["candidates.csv"]:
            cases[row["case"]].append(row)
        winners = []
        for rows in cases.values():
            valid = [r for r in rows if r["status"] == "complete"]
            best = max(valid, key=lambda r: float(r["skr_bps"]))
            winners.append(dict(best, converged=len(valid), protocol_space=len(rows),
                                all_protocols_converged=len(rows) == len(valid)))
        write_csv(output / "winners.csv", winners)
    atomic_json(output / "counts.json", counts)
    print(json.dumps(counts), flush=True)


def replay(name, factory, objective=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-horizon", type=int, default=2**20)
    parser.add_argument("--limit", type=int, help="maximum new candidate evaluations")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--errors-only", action="store_true", help="target the original FFT errors")
    if name == "heterogeneity":
        parser.add_argument("--case", choices=("slow-link", "low-fidelity-link"))
    args = parser.parse_args()
    logging.getLogger().setLevel(logging.ERROR)
    cap = args.max_horizon
    if not 2**19 <= cap < NO_CUTOFF or cap & (cap - 1):
        parser.error("use a power of two from 524288 to below the no-cutoff sentinel")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    output = RUNS / "toward-resolution" / name
    checkpoints = output / "checkpoints"
    tables, jobs = {}, defaultdict(lambda: defaultdict(list))
    for filename in FILES[name]:
        with (REFERENCE / name / filename).open(newline="") as stream:
            rows = tables[filename] = list(csv.DictReader(stream))
        print(filename, Counter(r["status"] for r in rows))
        for row in rows:
            if row["status"] == "complete":
                if float(row["coverage"]) < .999:
                    raise ValueError("Reference below threshold")
                continue
            cutoff = row.get("cutoff_bins", "none")
            key = tuple(json.loads(row["protocol"])), None if cutoff == "none" else int(cutoff)
            jobs[group(row)][key].append(row)
    print(f"{sum(map(len, jobs.values()))} distinct retries, cap {cap}", flush=True)
    if args.plan:
        return
    study = None
    if objective:
        ions = name == "ion-calibrated"
        study = factory(hardware="trapped-ion" if ions else name, checkpoints=checkpoints,
                        search="bayesian", objective=objective, shots=300,
                        max_horizon=cap, liu_single_photon=ions)
    evaluated = 0
    for point, candidates in jobs.items():
        if study:
            label = f"F{point.fidelity}-speed{point.speed}-memory{point.memory_multiplier:g}"
            run = study.evaluator(point, checkpoints / label)
        else:
            run = factory(point, checkpoints / point, cap)
        # First resolve cases already close to full input coverage.
        for (tree, cutoff), copies in sorted(candidates.items(),
                key=lambda item: -float(item[1][0]["coverage"] or 0)):
            record = run.records.get(run.task_id(tree, cutoff))
            if record is None or record["status"] != "complete":
                targeted = not args.errors_only or any(row["status"] == "error" for row in copies)
                if getattr(args, "case", None) and point != args.case:
                    targeted = False
                if targeted and (args.limit is None or evaluated < args.limit):
                    before = run.new_evaluations
                    record = run.evaluate(tree, cutoff)
                    evaluated += run.new_evaluations - before
                    if run.new_evaluations > before and evaluated % 25 == 0:
                        print(point, evaluated, "new evaluations", flush=True)
            if record:
                for row in copies:
                    update(row, record, run, study)
        run.input_distribution.cache_clear()
    export(output, tables)
    if any(r["status"] != "complete" for rows in tables.values() for r in rows):
        raise SystemExit(2)
