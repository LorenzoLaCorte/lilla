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


def test_reject_changed_candidate_list(tmp_path, monkeypatch):
    replay = import_module("script.paper.toward-resolution.replay")
    monkeypatch.setattr(replay, "REFERENCE", tmp_path)
    (tmp_path / "heterogeneity").mkdir()
    (tmp_path / "heterogeneity/candidates.csv").write_text("case,status\n")
    with pytest.raises(ValueError, match="Reference changed"):
        replay.verified_rows("heterogeneity", "candidates.csv")


def test_reject_skipped_horizon_and_unstable_metrics():
    from types import SimpleNamespace
    from src.optimization.gp_asymmetric_x_state import NumericalPolicy
    replay = import_module("script.paper.toward-resolution.replay")
    run = SimpleNamespace(policy=NumericalPolicy(), scenario=SimpleNamespace(bin_seconds=.005))
    m = dict(coverage=.99999, mean_time=10., key_rate=.01, key_rate_bps=2.,
             e_x=.01, e_z=.02, fidelity=.95, secret_fraction=.1,
             negativity=.4, negativity_per_second=8.)
    current = dict(horizon=1024, metrics=m)
    previous = dict(horizon=512, metrics=m.copy())
    record = dict(current, attempts=[previous, current], status="complete")
    row = {}
    replay.update(row, record, run, None)
    assert row["status"] == "complete"
    for invalid in (dict(horizon=256), dict(metrics=dict(m, coverage=.998)),
                    dict(metrics=dict(m, mean_time=11.)), dict(metrics=dict(m, e_x=float("nan")))):
        with pytest.raises(ValueError, match="Invalid checkpoint"):
            replay.update({}, dict(record, attempts=[dict(previous, **invalid), current]), run, None)


def test_joint_input_bound_and_coverage_modes(tmp_path):
    replay = import_module("script.paper.toward-resolution.replay")
    tree = tuple("d2 d3 s2 d1 d3 s1 d0 d3 s0 d3".split())
    p = .0027274926
    assert replay.distillation_bound(tree, 1, p, .99) == pytest.approx(2 * .99**.5 / (3**21 * p**22))
    assert replay.distillation_bound(tree, None, p, .99) == 0
    assert replay.distillation_bound(tree[:-1], 1, p, .99) == 0
    study = metro.Metropolitan40kmStudy(hardware="metropolitan", checkpoints=tmp_path,
                                      max_horizon=2**20, objective="skr", search="bayesian")
    run = study.evaluator(Point(.85, 1), tmp_path / "new")
    assert run.policy.coverage == .99
    strict = study.evaluator(Point(.85, 1), tmp_path / "strict", coverage=.999)
    assert strict.policy.coverage == .999
    assert strict.fingerprint != run.fingerprint
