"""Regression tests for the exploratory search, including resuming a partial batch."""
from importlib import import_module
import json

import pytest

driver = import_module("script.paper.optimization.run")
bo = import_module("script.paper.optimization.search")


@pytest.mark.parametrize("name,count", zip(driver.NAMES, (72, 64)))
def test_unique_grid(name, count):
    cells = list(driver.grid(name))
    assert len(cells) == len(set(cells)) == count
    assert all(p.speed == 1 or p.memory_multiplier == 1 for p in cells)


def test_resume_and_missing_observations(tmp_path):
    def run_at(directory):
        study = bo.study_for("metropolitan", directory, 48, 32768)
        return bo.make_run(study, list(driver.grid("metropolitan"))[-1], directory, .95)

    first = run_at(tmp_path/"partial")
    bo.search(first, 35)
    resumed = run_at(tmp_path/"partial")
    history = bo.search(resumed, 48)
    full = run_at(tmp_path/"full")
    assert history == bo.search(full, 48)
    assert len({h["finite_task"] for h in history}) == 48
    for step in history:
        f, b = (resumed.records[step[k]] for k in ("finite_task", "baseline_task"))
        assert f["protocol"] == b["protocol"] and b["cutoff"] is None
        assert step["score"] == f["score"]
    with pytest.raises(ValueError, match="more shots"):
        bo.search(resumed, 32)


def test_insufficient_mass_never_scores(tmp_path):
    study = bo.study_for("ion-calibrated", tmp_path, 1, 256)
    run = bo.make_run(study, next(driver.grid("ion-calibrated")), tmp_path, .95)
    entry = bo.search(run, 1)[0]
    assert entry["score"] is None
    record = run.records[entry["finite_task"]]
    assert record["status"] == "horizon_limited"
    assert record["attempts"][-1]["coverage"] < .95
    assert json.loads((tmp_path/"gp_history.json").read_text()) == [entry]


def test_budget_comparison_excludes_fixed_controls(tmp_path):
    from types import SimpleNamespace

    def record(score, cutoff):
        return dict(protocol=["s0", "s2", "s1"], cutoff=cutoff, score=score,
                    status="screened", horizon=512, seconds=.01, attempts=[{"coverage": .99}])

    records = {"first": record(3, 5), "last": record(6, 10),
               "baseline": record(4, None), "control": record(10, 15)}
    for k, rec in records.items():
        rec["task_id"] = k
    history = [dict(finite_task="first" if i < 300 else "last", baseline_task="baseline", point=[])
               for i in range(301)]
    run = SimpleNamespace(records=records, history=history, output_dir=tmp_path)
    row = bo.report(run, {"control"}, {"bin_ms": 5})
    assert row["best_through_300"] == 4
    assert row["best_through_budget"] == 6
    assert row["best_score"] == 10


def test_pruned_proposals_replaced_and_replayed(tmp_path, monkeypatch):
    def run_at(folder):
        study = bo.study_for("ion-calibrated", folder, 3, 32768)
        return bo.make_run(study, driver.Point(.99, 1, memory_multiplier=256), folder, .95)

    def proposals(run, past):
        for tree, cutoff in [(bo.SWAP, 100), (bo.DISTILL_ALL, 1), (bo.SWAP, 200), (bo.SWAP, 300)]:
            yield [0]*5, [0]*5, tree, cutoff

    monkeypatch.setattr(bo, "propose", proposals)
    run = run_at(tmp_path/"partial")
    history = bo.search(run, 2)
    assert history[0]["score"] > 0
    proof, = history[1]["exclusions"]
    assert proof["rate_upper"] < .999 * proof["witness_lower"]
    assert proof["witness_cutoff_bins"] == 100
    assert proof["task_id"] not in run.records
    resumed = run_at(tmp_path/"partial")
    history = bo.search(resumed, 3)
    assert history == bo.search(run_at(tmp_path/"full"), 3)
    summary = bo.report(resumed, set(), {"bin_ms": 5})
    assert summary["excluded"] == 1 and summary["proposals"] == 3
    assert proof["task_id"] in (resumed.output_dir/"exclusions.csv").read_text()


def test_validated_shortlist_and_matched_controls(tmp_path):
    validation = import_module("script.paper.optimization.validation")
    point = list(driver.grid("metropolitan"))[-1]
    study = bo.study_for("metropolitan", tmp_path, 4, validation.CAP)
    run = bo.make_run(study, point, tmp_path, .95)
    bo.search(run, 4)
    result = validation.validate(study, point, run, set(), tmp_path)
    assert result["validated"] >= 5
    import csv
    with (tmp_path/"validated.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len({r["protocol"] for r in rows if r["cutoff_bins"] == "none"}) == len({r["protocol"] for r in rows})
    complete = [r for r in rows if r["status"] == "complete"]
    assert all(min(float(r["coverage"]), float(r["previous_coverage"])) >= .999 for r in complete)
    assert result["best_score"] == max(float(r["key_rate_bps"]) for r in complete)
