"""Audit analytic comparisons against the saved grids and elementary cases."""
from importlib import import_module
from fractions import Fraction
import csv
import json

from script.paper import DATA
from src.scripts.run_interplay import Point
from collections import defaultdict

import pytest

prefix = "script.paper.optimization."
bounds = import_module(prefix + "rate_bounds")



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
    for filename in ("sweep.csv", "memory/sweep.csv"):
        for row in csv.DictReader((DATA/"optimization/search-300"/name/filename).read_text().splitlines()):
            if row["cutoff_bins"] != "none":
                key = tuple(json.loads(row["protocol"])), int(row["cutoff_bins"])
                point = Point(float(row["fidelity_in"]), int(row["speed"]),
                              memory_multiplier=float(row["memory_multiplier"]))
                cells[point][key] = row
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
