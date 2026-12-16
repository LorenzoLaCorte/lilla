"""Recheck shortlisted screens and pool them with the paper's converged candidates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from importlib import import_module
import json
import logging
from pathlib import Path

from script.paper import RUNS
from script.paper.plot_policy_regimes import interventions, REGIMES, TIE_TOLERANCE
from src.scripts.run_interplay import write_csv

driver = import_module("script.paper.toward-better-optimization.run")
replay = import_module("script.paper.toward-resolution.replay")


def rows(path):
    with path.open() as stream:
        yield from csv.DictReader(stream)


def key(row):
    cutoff = row["cutoff_bins"]
    return tuple(json.loads(row["protocol"])), None if cutoff == "none" else int(cutoff)


def policy(row):
    distill, cutoff = interventions(row)
    return REGIMES[1 + 2 * distill + cutoff]


def check(job):
    name, item, directory, output = job
    logging.disable(logging.WARNING)
    point = replay.group(item)
    folder = output/name/item["folder"]
    study = driver.study_for(name, folder, 1000, 2**20)
    run = driver.make_run(study, point, folder, .99)
    candidates = sorted((r for r in rows(directory/item["folder"]/"candidates.csv")
                         if r["status"] == "screened"), key=lambda r: -float(r["score"]))
    # Preserve both budget leaders even if displaced from the final top three.
    selected = {key(r) for r in candidates[:3]}
    # Protect tree diversity when nearby cutoffs dominate the shortlist.
    trees = set()
    for r in candidates:
        if r["protocol"] not in trees:
            selected.add(key(r))
            trees.add(r["protocol"])
            if len(trees) == 3:
                break
    for budget in (300, 1000):
        leader = next(r for r in candidates if r["first_proposal"] and int(r["first_proposal"]) <= budget)
        selected.add(key(leader))
    # Check unrestricted alternatives for every shortlisted tree.
    selected.update((tree, None) for tree in trees | {k[0] for k in selected})
    results = []
    for r in candidates:
        if key(r) not in selected:
            continue
        v = run.evaluate(*key(r))
        metrics = v.get("metrics") or {}
        previous = v["attempts"][-2]["metrics"] if len(v["attempts"]) >= 2 else {}
        results.append(dict(study=name, folder=item["folder"], protocol=r["protocol"],
                            cutoff_bins=r["cutoff_bins"], policy=policy(r), first=r["first_proposal"],
                            screen=float(r["score"]), status=v["status"], rate=v[run.score_field],
                            horizon=v["horizon"], coverage=metrics.get("coverage"),
                            mean_seconds=metrics.get("mean_time", 0)*run.scenario.bin_seconds
                            if metrics.get("mean_time") else None,
                            previous_coverage=previous.get("coverage")))
    valid = [r for r in results if r["status"] == "complete"]
    if valid:
        winner = max(valid, key=lambda row: row["rate"])
        tree, cutoff = key(winner)
        params = dict(run.parameters, protocol=tree, t_trunc=2*winner["horizon"],
                      mt_cut=replay.NO_CUTOFF if cutoff is None else cutoff)
        extra = run.evaluate_metrics(params)
        winner["extra_rate"] = extra[run.score_field]
        winner["extra_coverage"] = extra["coverage"]
        winner["extra_stable"] = replay.metrics_converged(
            run.records[run.task_id(tree, cutoff)]["metrics"], extra, run.policy)
    run.input_distribution.cache_clear()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=RUNS/"sws02-20261215")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    output = args.snapshot/"toward-final"
    output.mkdir(exist_ok=True)
    jobs, paper = [], {}
    for name in driver.NAMES:
        directory = args.snapshot/"toward-better-optimization"/name
        index = list(rows(directory/"index.csv"))
        assert {replay.group(r) for r in index} == set(driver.grid(name))
        for item in index:
            assert int(item["proposals"]) == 1000
            jobs.append((name, item, directory, output))
        for file in replay.FILES[name]:
            for r in rows(args.snapshot/"toward-resolution"/"coverage-99"/name/file):
                paper.setdefault((name, replay.group(r)), {})[key(r)] = r
    summary, checks = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for (name, item, directory, _), results in zip(jobs, pool.map(check, jobs)):
            checks.extend(results)
            original = paper[name, replay.group(item)]
            metric = item["metric"]
            old = max((r for r in original.values() if r["status"] == "complete"),
                      key=lambda r: float(r[metric]))
            prior = float(old[metric])
            valid = [r for r in results if r["status"] == "complete"]
            winner = max(valid, key=lambda r: r["rate"], default=None)
            score = winner["rate"] if winner else 0
            pooled = max(prior, score)
            eligible = [r for r in original.values() if r["status"] == "complete"]
            def display(data, best):
                if not best:
                    return REGIMES[0]
                def rate(r):
                    return r["rate"] if "rate" in r else float(r[metric])
                return policy(min((r for r in data if rate(r) >= (1-TIE_TOLERANCE)*best),
                                  key=lambda r: (sum(interventions(r)), -rate(r))))
            summary.append(dict(study=name, folder=item["folder"], metric=metric, paper=prior,
                                screened=float(item["best_score"]), checked=score if winner else None,
                                pooled=pooled, paper_class=display(eligible, prior),
                                pooled_class=display(eligible+valid, pooled),
                                paper_tree=old["protocol"], paper_cutoff=old["cutoff_bins"],
                                tree=winner["protocol"] if winner else None,
                                cutoff=winner["cutoff_bins"] if winner else None,
                                first=winner["first"] if winner else None,
                                usable=item["finite_observations"], excluded=item["excluded"],
                                **{f"screen_{n}":next(r["screen"] for r in results if r["first"] and int(r["first"])<=n)
                                   for n in (300,1000)}))
    write_csv(output/"checks.csv", checks)
    write_csv(output/"comparison.csv", summary)


if __name__ == "__main__":
    main()
