"""Select finalists from this search alone, then rank them at two horizons."""
import math

from src.optimization.gp_asymmetric_x_state import metrics_converged
from src.scripts.run_interplay import DISTILL_ALL, DISTILL_SIX, SWAP, summarize_record, write_csv
from .search import screen

# Each internal vertex stores the index of the segment on its right.
SWAPS = (SWAP, ("s0", "s1", "s2"), ("s1", "s0", "s2"),
         ("s1", "s2", "s0"), ("s2", "s1", "s0"))
BALANCED = tuple(tree + last for tree in (
    SWAP, DISTILL_ALL, ("s0", "s2", "d1", "d3", "s1"), DISTILL_SIX
) for last in ((), ("d3",)))
COVERAGE = .999
CAP = 2**18


def shortlist(run, references):
    tasks = set(references)
    for step in run.history:
        tasks.update((step["finite_task"], step["baseline_task"]))
    ranked = sorted((run.records[t] for t in sorted(tasks) if run.records[t]["score"] is not None),
                    key=lambda r: -r["score"])
    selected = {}
    trees = set()
    for i, record in enumerate(ranked):
        tree = tuple(record["protocol"])
        if i < 3 or (tree not in trees and len(trees) < 3):
            selected[tree, record["cutoff"]] = "search"
            trees.add(tree)
    # Unrestricted controls are also needed to compute the plotted gains.
    for tree in sorted(trees | set(SWAPS) | set(BALANCED)):
        selected.setdefault((tree, None), "unrestricted")
    return selected


def balanced_controls(run):
    """Screen one logarithmic cutoff grid for every level-symmetric tree."""
    limit = run.free_cutoff_bounds[1]
    grid = {0, limit, *run.cutoffs}
    grid.update(round(2**(i/4)) for i in range(math.ceil(4*math.log2(limit))))
    for tree in BALANCED:
        records = [screen(run, tree, c) for c in sorted(grid)]
        best = max(records, key=lambda r: r["score"] or 0)
        if best["score"] and best["score"] > 0:
            yield tree, best["cutoff"]


def validate(study, point, run, references, folder):
    selected = shortlist(run, references)
    for key in balanced_controls(run):
        selected.setdefault(key, "balanced")
    run.input_distribution.cache_clear()
    strict = study.evaluator(point, folder/"validation", coverage=COVERAGE, seed=run.seed)
    records = {}
    scores = {}

    def evaluate(key, origin):
        if key in records:
            return scores.get(key, -math.inf)
        record = strict.evaluate(*key)
        strict.input_distribution.cache_clear()
        attempts = record["attempts"]
        row = summarize_record(study, point, record, "swap" if key[0] in SWAPS else "distill")
        row.update(origin=origin, previous_coverage=None)
        if len(attempts) >= 2:
            row["previous_coverage"] = attempts[-2]["metrics"]["coverage"]
        if record["status"] == "complete":
            previous, current = attempts[-2:]
            pair = previous["metrics"], current["metrics"]
            if (previous["horizon"]*2 != current["horizon"] or current["metrics"] != record["metrics"]
                    or not metrics_converged(*pair, strict.policy)
                    or any(not all(map(math.isfinite, m.values())) or m["mean_time"] <= 0
                           or not COVERAGE <= m["coverage"] <= 1+1e-8 for m in pair)):
                raise ValueError(f"Invalid convergence record for {key}")
            scores[key] = record[run.score_field]
        records[key] = row
        return scores.get(key, -math.inf)

    for key, origin in selected.items():
        evaluate(key, origin)
    if not scores:
        raise RuntimeError(f"No converged candidates at {point}")

    # Refine the best positive finite cutoff on each competitive balanced tree.
    threshold = .9 * max(scores.values())
    for tree in BALANCED:
        options = [c for (t, c), value in scores.items()
                   if t == tree and c is not None and value > 0 and value >= threshold]
        if not options:
            continue
        center = max(options, key=lambda c: scores[tree, c])
        step = max(1, round(center/8))
        while step:
            choices = (center, max(0, center-step), min(run.free_cutoff_bounds[1], center+step))
            center = max(choices, key=lambda c: evaluate((tree, c), "refinement"))
            step //= 2

    rows = list(records.values())
    write_csv(folder/"validated.csv", rows)
    winner = records[max(scores, key=scores.get)]
    return dict(validated=len(scores), unresolved=len(rows)-len(scores),
                best_score=max(scores.values()), best_protocol=winner["protocol"],
                best_cutoff_bins=winner["cutoff_bins"])
