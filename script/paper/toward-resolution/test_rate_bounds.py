"""Audit analytic comparisons against the saved grids and elementary cases."""
from importlib import import_module
from fractions import Fraction
import json
from collections import defaultdict

import pytest

prefix = "script.paper.toward-resolution."
bounds = import_module(prefix + "rate_bounds")
replay = import_module(prefix + "replay")


def test_cutoff_order_and_zero_witness():
    tree = tuple("d2 d3 s2 d1 d3 s1 d0 d3 s0 d3".split())
    assert bounds.expand(tree) == (44, None)
    assert bounds.expand(("s0", "s2", "s1")) == (4, ("s", "s"))
    params = dict(p_gen=[.006545]*4, bin_seconds=.005)
    assert bounds.certificate(params, (tree, 1), True, (0, None)) is None
    witness = Fraction(1, 1000), (("s0", "s2", "s1"), 3)
    for c in (0, 1, 2):
        assert bounds.certificate(params, (tree, c), True, witness)
        assert bounds.upper(44, c, .006545, .005, True) <= bounds.upper(44, 2, .006545, .005, True)
    assert bounds.certificate(params, (tree, None), True, witness) is None
    assert bounds.certificate(params, (tree, 1000), True, witness) is None


@pytest.mark.parametrize("ions", [True, False])
def test_reference_grid(tmp_path, ions):
    if ions:
        cls = import_module(prefix + "run_trapped_ion_single_photon").ResolutionStudy
        name, metric = "ion-calibrated", "negativity_per_second"
    else:
        cls = import_module(prefix + "run_metropolitan_interplay_40km").Metropolitan40kmStudy
        name, metric = "metropolitan", "key_rate_bps"
    study = cls(hardware="trapped-ion" if ions else name, checkpoints=tmp_path, search="bayesian",
                objective="negativity" if ions else "skr", shots=300, max_horizon=2**20,
                liu_single_photon=ions)
    cells = defaultdict(dict)
    for filename in replay.FILES[name]:
        for row in replay.verified_rows(name, filename):
            if row["cutoff_bins"] != "none":
                key = tuple(json.loads(row["protocol"])), int(row["cutoff_bins"])
                cells[replay.group(row)][key] = row
    excluded = 0
    for index, (point, rows) in enumerate(cells.items()):
        run = study.evaluator(point, tmp_path / str(index))
        params = run.parameters
        p, dt = params["p_gen"][0], params["bin_seconds"]
        reference = bounds.best_witness(params, [k for k, r in rows.items()
                                                if r["status"] == "complete" and float(r[metric]) > 0], ions)
        for key, row in rows.items():
            n, levels = bounds.expand(key[0])
            if row["status"] == "complete":
                score = float(row[metric])
                assert score <= float(bounds.upper(n, key[1], p, dt, ions)) * 1.001 + 1e-12
                if levels:
                    assert float(bounds.witness(params, levels, key[1], ions)) <= score*1.001 + 1e-12
            else:
                proof = bounds.certificate(params, key, ions, reference)
                if proof:
                    assert 0 < proof["rate_upper"] < .999 * proof["witness_lower"]
                    excluded += 1
    assert excluded > 0


def test_dispatch_improves_bound_before_refilling_slot(tmp_path):
    from concurrent.futures import Future

    cls = import_module(prefix + "run_trapped_ion_single_photon").ResolutionStudy
    study = cls(hardware="trapped-ion", checkpoints=tmp_path, search="bayesian",
                objective="negativity", shots=300, max_horizon=2**20, liu_single_photon=True)
    run = study.evaluator(replay.Point(.99, 1, memory_multiplier=256), tmp_path)
    pruner = bounds.RatePruner(run.parameters, True)
    tree = ("s0", "s2", "s1")
    witness = tree, 100
    tight = ("d0", "d1", "d2", "d3", *tree), 1
    unrestricted = tree, None
    jobs = {key: [dict(status="horizon_limited", candidate_source="bayesian")]
            for key in (witness, tight, unrestricted)}
    submitted = []

    class Pool:
        def submit(self, fn, config, key):
            submitted.append(key)
            future = Future()
            future.set_result(dict(status="complete", metrics={run.score_field: 1e6}))
            return future

    assert pruner.proof(tight) is None
    for key, result in replay.dispatch(Pool(), 1, None, jobs, pruner, jobs):
        if result:
            replay.observe(pruner, run, key, jobs[key], result)
    assert submitted == [witness, unrestricted]
    row = jobs[tight][0]
    assert row["status"] == "excluded" and row["original_status"] == "horizon_limited"
    assert 0 < row["rate_upper"] < .999 * row["witness_lower"] < 1
    assert not replay.exclude(pruner, tight, [dict(status="complete")])
    assert bounds.RatePruner(run.parameters, True, [witness]).proof(tight) == pruner.proof(tight)
