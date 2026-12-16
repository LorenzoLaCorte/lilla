"""Replay fixed candidates, preserving original rows, panel membership and proposal counts."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
import fcntl
import hashlib
import math
import multiprocessing
import os
import time
from datetime import timedelta
from pathlib import Path
from collections import defaultdict, Counter
import csv
import json
import logging

from script.paper import REFERENCE, RUNS
from .rate_bounds import RatePruner
from src.optimization.gp_asymmetric_x_state import NO_CUTOFF, atomic_json, metrics_converged
from src.scripts.run_interplay import Point, summarize_record, write_csv

FILES = {
    "heterogeneity": ("candidates.csv",),
    "metropolitan": ("memory/sweep.csv", "sweep.csv", "matched-cutoff-candidates.csv"),
    "ion-calibrated": ("memory/sweep.csv", "sweep.csv"),
}


def verified_rows(name, filename):
    # Pin the exact baseline CSVs checked against the two-horizon records.
    manifest = json.loads(Path(__file__).with_name("reference-sha256.json").read_text())
    path = REFERENCE / name / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[f"{name}/{filename}"]:
        raise ValueError(f"Reference changed since the convergence audit: {path}")
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def group(row):
    if "case" in row:
        return row["case"]
    return Point(float(row["fidelity_in"]), int(row["speed"]),
                 memory_multiplier=float(row["memory_multiplier"]))


def update(row, record, run, study):
    attempts = record["attempts"]
    if record["status"] == "complete":
        if len(attempts) < 2:
            raise ValueError("Two horizons required")
        previous, current = attempts[-2:]
        pair = previous["metrics"], current["metrics"]
        if (previous["horizon"] * 2 != current["horizon"]
                or current["horizon"] != record["horizon"]
                or current["metrics"] != record["metrics"]
                or any(not math.isfinite(v) for m in pair for v in m.values())
                or any(not run.policy.coverage <= m["coverage"] <= 1 + 1e-8 for m in pair)
                or any(m["mean_time"] <= 0 for m in pair)
                or not metrics_converged(*pair, run.policy)):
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
            row.update(skr_bps=metrics["key_rate_bps"],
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
    if "sweep.csv" in tables:
        fields = ("sweep_axis", "fidelity_in", "speed", "memory_multiplier", "p_gen", "bin_ms",
                  "protocol", "cutoff_bins", "expanded_leaves", "rate_upper", "witness_lower",
                  "witness_tree", "witness_cutoff_bins", "max_excluded_cutoff_bins")
        with (output / "exclusions.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("source", *fields))
            writer.writeheader()
            for name, rows in tables.items():
                for row in rows:
                    if row["status"] == "excluded":
                        writer.writerow(dict(source=name, **{k: row[k] for k in fields}))
    print(json.dumps(counts), flush=True)


def make_run(factory, study, point, directory, cap, coverage):
    if study:
        return study.evaluator(point, directory, coverage=coverage)
    return factory(point, directory, cap, coverage=coverage)


@lru_cache(maxsize=1)
def worker_run(factory, study, point, directory, cap, coverage):
    # Only initialization writes shared metadata. Each evaluation has one owner.
    logging.getLogger().setLevel(logging.ERROR)
    with (directory / ".initialize.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return make_run(factory, study, point, directory, cap, coverage)


def evaluate_one(config, key):
    run = worker_run(*config)
    try:
        return run.evaluate(*key)
    finally:
        run.input_distribution.cache_clear()


def distillation_bound(tree, cutoff, p_gen, coverage):
    """Necessary final H for two passing horizons when the last join distils.

    For a fixed completion bin, each successful binary join admits at most
    2C+1 child time pairs. An expanded tree with n independent elementary
    generation streams therefore has per-bin probability <= p^n (2C+1)^(n-1).
    This union bound ignores operation failures. See README for assumptions.
    """
    if cutoff is None or tree[-1] != "d3":
        return 0.
    leaves = [1] * 4
    for step in tree[:-1]:
        i = int(step[1:])
        if step.startswith("d"):
            leaves[i] *= 2
        else:
            right = next(j for j in range(i+1, 4) if leaves[j])
            leaves[right] += leaves[i]
            leaves[i] = 0
    n = leaves[3]
    mass_per_bin = p_gen**n * (2 * cutoff + 1)**(n-1)
    return 2 * math.sqrt(coverage) / mass_per_bin


def replay(name, factory, objective=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-horizon", type=int, default=2**20)
    parser.add_argument("--coverage", type=float, choices=(.99, .999), default=.99,
                        help="minimum joint input mass at both horizons (default 0.99)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="maximum new candidate evaluations")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--check", action="store_true", help="audit and export without evaluating new candidates")
    parser.add_argument("--errors-only", action="store_true", help="target the original FFT errors")
    if name == "heterogeneity":
        parser.add_argument("--case", choices=("slow-link", "low-fidelity-link"))
    args = parser.parse_args()
    logging.getLogger().setLevel(logging.ERROR)
    if args.workers < 1:
        parser.error("workers must be positive")
    cap = args.max_horizon
    if not 2**19 <= cap < NO_CUTOFF or cap & (cap - 1):
        parser.error("use a power of two from 524288 to below the no-cutoff sentinel")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    root = RUNS / "toward-resolution"
    output = (root / "coverage-99" if args.coverage == .99 else root) / name
    checkpoints = output / "checkpoints"
    controls = defaultdict(set)
    tables, jobs = {}, defaultdict(lambda: defaultdict(list))
    for filename in FILES[name]:
        rows = tables[filename] = verified_rows(name, filename)
        print(filename, Counter(r["status"] for r in rows))
        for row in rows:
            if row["status"] == "complete":
                if float(row["coverage"]) < .999:
                    raise ValueError("Reference below threshold")
                if objective and row["cutoff_bins"] != "none" and filename.endswith("sweep.csv"):
                    metric = "key_rate_bps" if objective == "skr" else "negativity_per_second"
                    if float(row[metric]) > 0:
                        controls[group(row)].add((tuple(json.loads(row["protocol"])), int(row["cutoff_bins"])))
                continue
            cutoff = row.get("cutoff_bins", "none")
            key = tuple(json.loads(row["protocol"])), None if cutoff == "none" else int(cutoff)
            jobs[group(row)][key].append(row)
    print(f"{sum(map(len, jobs.values()))} distinct retries, cap {cap}, coverage {args.coverage}, {args.workers} workers", flush=True)
    if objective:
        bounds = [distillation_bound(tree, cutoff, float(copies[0]["p_gen"]), args.coverage)
                  for candidates in jobs.values() for (tree, cutoff), copies in candidates.items()]
        print(f"{name}: {sum(b > cap for b in bounds)} retries provably need more bins "
              f"than this cap for two horizons. Largest necessary lower bound {max(bounds):.3g} bins.",
              flush=True)
    study = None
    if objective:
        ions = name == "ion-calibrated"
        study = factory(hardware="trapped-ion" if ions else name, checkpoints=checkpoints,
                        search="bayesian", objective=objective, shots=300,
                        max_horizon=cap, liu_single_photon=ions)
    if args.plan and not study:
        return
    output.mkdir(parents=True, exist_ok=True)
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            process_jobs(pool, args, factory, study, checkpoints, jobs, controls)
        if args.plan:
            return
        export(output, tables)
    if any(r["status"] not in ("complete", "excluded") for rows in tables.values() for r in rows):
        raise SystemExit(2)


def observe(pruner, run, key, copies, record):
    # Only main sweep protocols can establish the main sweep optimum.
    if (pruner and record["status"] == "complete" and key[1] is not None
            and record["metrics"][run.score_field] > 0
            and any("candidate_source" in row for row in copies)):
        pruner.consider(key)


def exclude(pruner, key, copies):
    if not pruner or any(row["status"] == "complete" for row in copies):
        return False
    proof = pruner.proof(key)
    if not proof:
        return False
    for row in copies:
        row.setdefault("original_status", row["status"])
        row.update(proof, status="excluded")
    return True


def dispatch(pool, workers, config, keys, pruner, candidates):
    """Yield each result before filling its slot so the caller can improve the bound."""
    queue = iter(keys)
    pending = {}
    while True:
        while len(pending) < workers:
            key = next(queue, None)
            if key is None:
                break
            if exclude(pruner, key, candidates[key]):
                yield key, None
            else:
                pending[pool.submit(evaluate_one, config, key)] = key
        if not pending:
            return
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            yield pending.pop(future), future.result()


def process_jobs(pool, args, factory, study, checkpoints, jobs, controls):
    batches = []
    total = excluded = 0
    for point, candidates in jobs.items():
        label = f"F{point.fidelity}-speed{point.speed}-memory{point.memory_multiplier:g}" if study else point
        config = factory, study, point, checkpoints / label, args.max_horizon, args.coverage
        run = make_run(*config)
        pruner = RatePruner(run.parameters, study.ions, controls[point]) if study else None
        # Validate and restore all completed witnesses before deciding any retries.
        for key, copies in candidates.items():
            record = run.records.get(run.task_id(*key))
            if record and record["status"] == "complete":
                merge(key, copies, record, run, study)
                observe(pruner, run, key, copies, record)
        keys = []
        for key, copies in sorted(candidates.items(), key=lambda item: -float(item[1][0]["coverage"] or 0)):
            record = run.records.get(run.task_id(*key))
            if record and record["status"] == "complete":
                continue
            if exclude(pruner, key, copies):
                excluded += 1
                continue
            targeted = not args.errors_only or any(row["status"] == "error" for row in copies)
            if getattr(args, "case", None) and point != args.case:
                targeted = False
            needs_work = not record or (record["status"] != "complete"
                                        and record.get("horizon", 0) < args.max_horizon)
            if not args.check and needs_work and targeted and (args.limit is None or total < args.limit):
                keys.append(key)
                total += 1
            elif record:
                merge(key, copies, record, run, study)
        run.records.clear()
        if keys:
            batches.append((label, candidates, config, run, keys, pruner))
    print(f"{checkpoints.parent.name}: {excluded} distinct rate exclusions, "
          f"{args.workers} workers, {total} candidates queued before dynamic pruning", flush=True)
    if args.plan:
        return
    start = time.monotonic()
    processed = skipped = 0
    for label, candidates, config, run, keys, pruner in batches:
        initial = pruner.reference if pruner else None
        for key, record in dispatch(pool, args.workers, config, keys, pruner, candidates):
            if record is None:
                skipped += 1
            else:
                merge(key, candidates[key], record, run, study)
                observe(pruner, run, key, candidates[key], record)
            processed += 1
            if processed % 25 == 0 or processed == total:
                seconds = (time.monotonic() - start) * (total - processed) / processed
                print(f"{config[3].parent.parent.name} {label} {processed}/{total} "
                      f"({skipped} skipped dynamically) "
                      f"estimated time remaining {timedelta(seconds=round(seconds))}", flush=True)
        # Apply the final bound to earlier unresolved attempts too. Keep their
        # evaluation JSON intact and make the export reproducible with --check.
        if pruner and pruner.reference != initial:
            for key, copies in candidates.items():
                exclude(pruner, key, copies)


def merge(key, copies, record, run, study):
    if (record["task_id"] != run.task_id(*key) or tuple(record["protocol"]) != key[0]
            or record["cutoff"] != key[1] or record["fingerprint"] != run.fingerprint):
        raise ValueError("Checkpoint does not match requested candidate")
    if study and record["status"] == "complete":
        bound = distillation_bound(*key, float(copies[0]["p_gen"]), run.policy.coverage)
        if record["horizon"] < bound * (1 - 1e-12):
            raise ValueError("Accepted horizon contradicts the elementary generation bound")
    for row in copies:
        update(row, record, run, study)
