"""Cross-check prefix accounting against longer full-distribution evaluations."""
from importlib import import_module

import numpy as np
import pytest

from script.paper.run_metropolitan_interplay_40km import Metropolitan40kmStudy
from script.paper.run_trapped_ion_single_photon import CalibratedIonStudy
from src.scripts.run_interplay import Point

metro = import_module("script.paper.toward-resolution.run_metropolitan_interplay_40km")
ion = import_module("script.paper.toward-resolution.run_trapped_ion_single_photon")


@pytest.mark.parametrize("original,extended,hardware,objective,speed", [
    (Metropolitan40kmStudy, metro.Metropolitan40kmStudy, "metropolitan", "skr", 256),
    (CalibratedIonStudy, ion.ResolutionStudy, "trapped-ion", "negativity", 64),
])
def test_prefix(tmp_path, original, extended, hardware, objective, speed):
    point = Point(.95, speed)
    options = dict(hardware=hardware, search="bayesian", objective=objective,
                   checkpoints=tmp_path, max_horizon=2**15, liu_single_photon=objective == "negativity")
    base = original(**options).evaluator(point, tmp_path / "base")
    retry = extended(**options).evaluator(point, tmp_path / "retry")
    for tree in [("d1", "s1", "s2", "s0"), ("s0", "s1", "s2"),
                 ("d0", "s1", "s2", "s0"), ("s0", "s2", "s1", "d3")]:
        control = base.evaluate_metrics(dict(base.parameters, protocol=tree, mt_cut=3, t_trunc=4096))
        result = retry.evaluate_metrics(dict(retry.parameters, protocol=tree, mt_cut=3, t_trunc=1024))
        assert result["coverage"] >= .999
        for key in ("fidelity", "mean_time", "key_rate_bps", "negativity_per_second"):
            assert result[key] == pytest.approx(control[key], rel=1e-8, abs=1e-10)
    # A short prefix must agree even when most mass arrives later.
    for tree in [("d0", "s0"), ("s0", "d1")]:
        short = retry.input_distribution(2, tree, 0, 16)
        long = retry.input_distribution(2, tree, 0, 512)
        np.testing.assert_allclose(short[0], long[0][:16], atol=1e-12)
        np.testing.assert_allclose(short[0][:, None] * short[1],
                                   long[0][:16, None] * long[1][:16], atol=1e-12)
