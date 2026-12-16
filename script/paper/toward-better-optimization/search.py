"""Batched GP search over the paper's five tree/cutoff coordinates."""
from importlib import import_module
import json
import math
import time

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

from src.optimization.gp_asymmetric_x_state import NO_CUTOFF, atomic_json
from src.scripts.run_interplay import DISTILL_ALL, DISTILL_SIX, SWAP, write_csv

RatePruner = import_module("script.paper.toward-resolution.rate_bounds").RatePruner

BATCH = 16
POOL = 1024
SEED = 42


def make_run(study, point, folder, coverage):
    # Reuse the two resolution evaluators, including their survival-bin handling.
    return study.evaluator(point, folder, coverage=coverage)


def study_for(name, folder, shots, cap):
    ions = name == "ion-calibrated"
    module = import_module("script.paper.toward-resolution.run_" + (
        "trapped_ion_single_photon" if ions else "metropolitan_interplay_40km"))
    cls = module.ResolutionStudy if ions else module.Metropolitan40kmStudy
    return cls(hardware="trapped-ion" if ions else "metropolitan", checkpoints=folder,
               search="bayesian", objective="negativity" if ions else "skr",
               shots=shots, max_dists=1, max_horizon=cap, liu_single_photon=ions)


def screen(run, tree, cutoff):
    """One qualifying horizon suffices for ranking. Missing scores stay missing."""
    task = run.task_id(tree, cutoff)
    if task in run.records:
        return run.records[task]
    start = time.monotonic()
    record = dict(task_id=task, fingerprint=run.fingerprint, protocol=list(tree), cutoff=cutoff,
                  status="horizon_limited", score=None, attempts=[])
    initial = 2**math.ceil(math.log2(8/min(run.parameters["p_gen"])))
    horizon = min(run.max_horizon, max(256, initial))
    while True:
        record["horizon"] = horizon
        params = dict(run.parameters, protocol=tree, t_trunc=horizon,
                      mt_cut=NO_CUTOFF if cutoff is None else cutoff)
        try:
            metrics = run.evaluate_metrics(params)
            coverage = metrics["coverage"]
            if not math.isfinite(coverage) or not 0 <= coverage <= 1+1e-8:
                raise FloatingPointError("invalid probability mass")
            usable = coverage >= run.policy.coverage and metrics["mean_time"] is not None
            if usable:
                if metrics["mean_time"] <= 0 or not all(map(math.isfinite, metrics.values())):
                    raise FloatingPointError("invalid score")
            record["attempts"].append(dict(horizon=horizon, coverage=coverage))
            if usable:
                record.update(status="screened", metrics=metrics, score=metrics[run.score_field])
                break
        except (ValueError, FloatingPointError, OverflowError) as error:
            # Some short FFTs fail physicality checks. Try the next horizon.
            record["attempts"].append(dict(horizon=horizon, error=str(error)))
            if horizon == run.max_horizon:
                record.update(status="error", error=str(error))
        if horizon == run.max_horizon:
            break
        horizon = min(2*horizon, run.max_horizon)
    record["seconds"] = time.monotonic()-start
    run.save(record)
    return record


def propose(run, past):
    """Refit once per batch. Reconstruct a partial batch from its starting history."""
    rng = np.random.default_rng([run.seed, len(past)])
    used = {step["finite_task"] for step in past}
    used.update(r["task_id"] for step in past for r in step["exclusions"])
    observed = [step for step in past if step["score"] is not None]
    model = None
    if len(observed) >= run.initial_points:
        model = GaussianProcessRegressor(kernel=Matern(length_scale=.25, nu=2.5),
                                         normalize_y=True, optimizer=None, alpha=1e-5)
        model.fit([s["unit"] for s in observed], [s["score"] for s in observed])
    for _ in range(10):
        x = rng.random((POOL, 5))
        x[:, 0] = rng.integers(8, size=POOL)/7
        if model is not None:
            # Also explore nearby cutoffs on the most promising decoded trees.
            leaders = sorted(observed, key=lambda s: s["score"], reverse=True)[:16]
            for i in range(POOL//4):
                x[i, :4] = leaders[i % len(leaders)]["unit"][:4]
            # Accelerate can leave stale FP flags on macOS. Validate actual predictions.
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                mean, std = model.predict(x, return_std=True)
            if not np.isfinite(mean).all() or not np.isfinite(std).all():
                raise FloatingPointError("Nonfinite acquisition prediction")
            ranking = np.argsort(-(mean + 1.96*std))
            # Reserve two random probes to keep exploring even on flat objectives.
            order = [POOL-1, POOL-2, *ranking]
        else:
            order = range(POOL)
            if not past:
                x[0] = [0, 1, .5, 0, 0]
        for i in order:
            u = x[i].tolist()
            point = [round(7*u[0]), u[1], 2*u[2]-1, u[3],
                     u[4]*math.log1p(run.free_cutoff_bounds[1])]
            tree = run.decode_protocol(point, run.scenario.nodes, run.max_dists, run.seed)
            cutoff = run._decode_cutoff(point[-1])
            key = run.task_id(tree, cutoff)
            if key in used:
                continue
            used.add(key)
            yield u, point, tree, cutoff
    raise RuntimeError("Cannot fill the batch with distinct non-excluded candidates")


def search(run, shots, reference_ids=()):
    if shots < len(run.history):
        raise ValueError("Saved run has more shots than requested. Use a fresh output directory.")
    if run.score_field not in ("key_rate_bps", "negativity_per_second"):
        raise ValueError("Unsupported rate objective")
    pruner = RatePruner(run.parameters, run.score_field == "negativity_per_second")

    def observe(task):
        record = run.records[task]
        if record["status"] == "screened" and record["score"] > 0:
            # The screen only identifies a feasible tree. Its approximate
            # numerical score is never used as a lower bound.
            pruner.consider((tuple(record["protocol"]), record["cutoff"]))

    for task in sorted(reference_ids):
        observe(task)
    # Replay only the committed prefix. A crash can leave later evaluations
    # on disk, which must not influence earlier pruning decisions.
    start = len(run.history)//BATCH*BATCH
    for step in run.history[:start]:
        observe(step["finite_task"])
    for start in range(start, shots, BATCH):
        if len(run.history) == shots:
            break
        stream = propose(run, run.history[:start])
        for index in range(start, min(shots, start+BATCH)):
            exclusions = []
            while True:
                unit, point, tree, cutoff = next(stream)
                task = run.task_id(tree, cutoff)
                proof = pruner.proof((tuple(tree), cutoff))
                if not proof or task in reference_ids:
                    break
                exclusions.append(dict(task_id=task, protocol=json.dumps(tree),
                                       cutoff_bins=cutoff, point=json.dumps(point),
                                       status="excluded", **proof))
            if index < len(run.history):
                saved = run.history[index]
                if saved["finite_task"] != task or saved["exclusions"] != exclusions:
                    raise ValueError("Partial batch replay differs from the saved search")
            else:
                finite = screen(run, tree, cutoff)
                baseline = screen(run, tree, None)
                run.history.append(dict(unit=unit, point=point, finite_task=task,
                                        baseline_task=baseline["task_id"], score=finite["score"],
                                        exclusions=exclusions))
            observe(task)
        atomic_json(run.output_dir / "gp_history.json", run.history)
    return run.history


def controls(run, ions):
    trees = (SWAP, ("d1", *SWAP), DISTILL_ALL)
    if not ions:
        trees += (DISTILL_SIX,)
    return {screen(run, tree, c)["task_id"] for tree in trees for c in (None, *run.cutoffs)}


def report(run, reference_ids, info):
    trace, candidates = [], {}
    best = None
    for i, step in enumerate(run.history, 1):
        finite = run.records[step["finite_task"]]
        baseline = run.records[step["baseline_task"]]
        for r in (finite, baseline):
            candidates.setdefault(r["task_id"], i)
        if finite["score"] is not None:
            best = finite["score"] if best is None else max(best, finite["score"])
        trace.append(dict(proposal=i, protocol=json.dumps(finite["protocol"]), cutoff_bins=finite["cutoff"],
                          status=finite["status"], score=finite["score"], best_finite=best,
                          unrestricted_status=baseline["status"], unrestricted_score=baseline["score"],
                          point=json.dumps(step["point"])))
    rows = []
    for task in sorted(reference_ids | candidates.keys()):
        r = run.records[task]
        metrics = r.get("metrics", {})
        rows.append(dict(**info, protocol=json.dumps(r["protocol"]),
                         cutoff_bins="none" if r["cutoff"] is None else r["cutoff"],
                         cutoff_ms="none" if r["cutoff"] is None else r["cutoff"]*info["bin_ms"],
                         mean_seconds=metrics["mean_time"]*info["bin_ms"]/1000 if metrics else None,
                         first_proposal=candidates.get(task), control=task in reference_ids,
                         status=r["status"], score=r["score"], horizon=r["horizon"],
                         coverage_at_horizon=r["attempts"][-1].get("coverage"),
                         error=r.get("error"), seconds=r["seconds"], **metrics))
    excluded = [dict(before_proposal=i, **r) for i, step in enumerate(run.history, 1)
                for r in step.get("exclusions", ())]
    write_csv(run.output_dir/"exclusions.csv", excluded)
    write_csv(run.output_dir/"trace.csv", trace)
    write_csv(run.output_dir/"candidates.csv", rows)
    ranked = sorted((r for r in rows if r["score"] is not None), key=lambda r: -r["score"])
    winner = ranked[0] if ranked else {}
    if ranked:
        write_csv(run.output_dir/"shortlist.csv", ranked[:10])

    # Compare budgets within this same trajectory, including matched no-cutoff
    # evaluations. Exclude separately added controls from both budget scores.
    def budget_best(steps):
        return max((t[field] for t in steps for field in ("score", "unrestricted_score")
                    if t[field] is not None), default=None)

    return dict(**info, proposals=len(trace), excluded=len(excluded),
                finite_observations=sum(t["score"] is not None for t in trace),
                best_through_300=budget_best(trace[:300]) if len(trace) >= 300 else None,
                best_through_budget=budget_best(trace),
                best_finite=best, candidates=len(rows), screened=len(ranked),
                errors=sum(r["status"] == "error" for r in rows), best_score=winner.get("score"),
                best_protocol=winner.get("protocol"), best_cutoff_bins=winner.get("cutoff_bins"),
                simulation_seconds=sum(r["seconds"] for r in rows))
