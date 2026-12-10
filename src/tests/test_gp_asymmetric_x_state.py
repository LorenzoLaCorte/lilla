"""Regression checks for joint search, numerical status, and restart semantics."""

from dataclasses import replace
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from src.optimization.gp_asymmetric_x_state import (
    JointEvaluator, NumericalPolicy, Scenario, cutoff_grid, decode_protocol,
    metrics_converged, physical_metrics, run_search,
)
from src.scripts.gp_x_state import five_node_cases, main, metropolitan_cases, noise_cases
from src.utils.utility_functions import secret_key_rate
from src.core.pauli_adc.state import RealXState


def fast_scenario(nodes=3):
    return Scenario(nodes=nodes, p_gen=0.8, p_swap=0.95, fidelity=0.98,
                    pauli_mode_decay_rates=(0.0001,) * 3, amplitude_damping_rate=0.0001)


def evaluator(path, **kwargs):
    options = dict(max_dists=0, cutoffs=(4, 16), seed=42, initial_points=3,
                   max_horizon=4096)
    options.update(kwargs)
    return JointEvaluator(fast_scenario(), NumericalPolicy(initial_horizon=32), path, **options)


def test_logarithmic_cutoffs_are_integer_bins():
    assert cutoff_grid(1, 1000, 4) == (1, 10, 100, 1000)
    assert cutoff_grid(1, 2, 20) == (1, 2)
    assert cutoff_grid(7, 7, 1) == (7,)
    with pytest.raises(ValueError):
        cutoff_grid(0, 100, 4)


def test_decoder_is_repeatable_cutoff_independent_and_preserves_global_rng():
    point = [4, 0.75, -0.4, 0.6, 0]
    np.random.seed(917)
    before = np.random.get_state()
    first = decode_protocol(point, 5, 1, 42)
    after = np.random.get_state()
    assert_allclose(before[1], after[1])
    assert before[2:] == after[2:]
    np.random.normal(size=100)
    assert decode_protocol(point, 5, 1, 42) == first
    assert decode_protocol([*point[:4], 8], 5, 1, 42) == first
    assert sum(step.startswith("d") for step in first) == 4


def test_metrics_match_pooled_bb84_objective():
    pmf = np.array([0.0, 0.25, 0.75])
    states = np.tile([1, 0.02, 0.01, 0.94, 0.96, -0.93], (3, 1))
    metrics = physical_metrics(pmf, states)
    assert metrics["e_x"] == pytest.approx(0.02)
    assert metrics["e_z"] == pytest.approx(0.03)
    assert metrics["key_rate"] == pytest.approx(secret_key_rate(
        pmf, states, extrapolation=False, state_type=RealXState))


def test_coverage_alone_does_not_establish_convergence():
    previous = dict(coverage=0.99999, mean_time=100.0, e_x=0.1, e_z=0.1,
                    fidelity=0.85, secret_fraction=0.0, key_rate=0.0)
    assert not metrics_converged(previous, dict(previous, mean_time=150.0), NumericalPolicy())
    assert metrics_converged(previous, previous, NumericalPolicy())


def test_cache_separates_cutoffs_and_rejects_changed_settings(tmp_path):
    run = evaluator(tmp_path)
    finite = run.evaluate(("s0",), 4)
    baseline = run.evaluate(("s0",), None)
    assert finite["status"] == baseline["status"] == "complete"
    assert finite["task_id"] != baseline["task_id"]
    assert run.new_evaluations == 2
    resumed = evaluator(tmp_path, max_evaluations=0)
    assert resumed.evaluate(("s0",), 4) == finite
    assert resumed.new_evaluations == 0
    with pytest.raises(ValueError, match="Incompatible"):
        JointEvaluator(replace(fast_scenario(), fidelity=0.97), run.policy, tmp_path,
                       max_dists=0, cutoffs=(4, 16), initial_points=3)
    with pytest.raises(ValueError, match="Incompatible"):
        JointEvaluator(fast_scenario(), replace(run.policy, coverage=0.99), tmp_path,
                       max_dists=0, cutoffs=(4, 16), initial_points=3)


def pulse_simulator(params, segments):
    size = params["t_trunc"]
    pmf = np.zeros(size)
    pmf[1] = 1.0
    # A physically valid maximally mixed state: a converged zero key rate.
    return pmf, np.tile([1., 0., 0., 0., 0., 0.], (size, 1))


def test_numerical_errors_remain_distinct_from_physical_zero(tmp_path):
    run = evaluator(tmp_path)
    run.simulator.asymmetric_heterogeneous_protocol = pulse_simulator
    zero = run.evaluate(("s0",), 4)
    assert zero["status"] == "complete" and zero["key_rate"] == 0.0

    def fail(params, segments):
        raise ValueError("nonphysical numeric result")

    run.simulator.asymmetric_heterogeneous_protocol = fail
    error = run.evaluate(("s0",), 16)
    assert error["status"] == "error" and error["key_rate"] is None
    assert "nonphysical" in error["error"]


def test_horizon_limited_evaluation_continues_with_larger_resource_cap(tmp_path):
    run = evaluator(tmp_path, max_horizon=32)
    run.simulator.asymmetric_heterogeneous_protocol = pulse_simulator
    unresolved = run.evaluate(("s0",), 4)
    # One horizon has perfect coverage, but cannot demonstrate convergence.
    assert unresolved["status"] == "horizon_limited"
    assert unresolved["key_rate"] is None
    resumed = evaluator(tmp_path, max_horizon=128)
    resumed.simulator.asymmetric_heterogeneous_protocol = pulse_simulator
    complete = resumed.evaluate(("s0",), 4)
    assert complete["status"] == "complete"
    assert [row["horizon"] for row in complete["attempts"]] == [32, 64]


def test_resume_between_finite_and_baseline_reproduces_uninterrupted_gp(tmp_path):
    options = dict(max_dists=1, cutoffs=(4, 16), initial_points=2,
                   max_horizon=4096, seed=42, shots=4)
    scenario = fast_scenario()
    policy = NumericalPolicy(initial_horizon=32)
    partial = run_search(scenario, policy, tmp_path / "resumed", max_evaluations=1, **options)
    assert partial["budget_reached"] and partial["completed_gp_proposals"] == 0
    resumed = run_search(scenario, policy, tmp_path / "resumed", **options)
    full = run_search(scenario, policy, tmp_path / "full", **options)
    assert resumed["completed_gp_proposals"] == full["completed_gp_proposals"] == 4
    assert json.loads((tmp_path / "resumed/gp_history.json").read_text()) == json.loads(
        (tmp_path / "full/gp_history.json").read_text())
    assert resumed["gp"]["best"]["key_rate"] == full["gp"]["best"]["key_rate"]
    cached = run_search(scenario, policy, tmp_path / "resumed", **options)
    assert cached["new_evaluations"] == 0


def test_free_search_seeds_zero_and_resumes_with_off_grid_cutoffs(tmp_path):
    options = dict(max_dists=0, cutoffs=(4, 16), free_cutoff_bounds=(2, 32),
                   initial_points=4, shots=6, max_horizon=4096, optimizer="both")
    scenario = fast_scenario()
    policy = NumericalPolicy(initial_horizon=32)
    resumed_path = tmp_path / "resumed"
    partial = run_search(scenario, policy, resumed_path, max_evaluations=1, **options)
    assert partial["budget_reached"]
    summary = run_search(scenario, policy, resumed_path, **options)
    run_search(scenario, policy, tmp_path / "uninterrupted", **options)
    history = json.loads((resumed_path / "gp_history.json").read_text())
    assert history == json.loads((tmp_path / "uninterrupted/gp_history.json").read_text())
    rows = [json.loads((resumed_path / "evaluations" / f"{step['finite_task']}.json").read_text())
            for step in history]
    assert rows[0]["cutoff"] == 0 and rows[0]["status"] == "complete"
    assert all(isinstance(row["cutoff"], int) and 2 <= row["cutoff"] <= 32 for row in rows[1:])
    assert any(row["cutoff"] not in (4, 16) for row in rows[1:])
    baseline = resumed_path / "evaluations" / f"{history[0]['baseline_task']}.json"
    assert json.loads(baseline.read_text())["cutoff"] is None
    assert summary["brute_force"]["expected"] == summary["brute_force"]["complete"] == 3
    assert summary["comparison"]["same_cutoff_space"] is False
    assert summary["comparison"]["gp_to_bf_ratio"] is None


def test_unresolved_gp_samples_are_not_told_as_zero_and_can_be_recovered(tmp_path):
    small = evaluator(tmp_path, max_horizon=32)
    small.simulator.asymmetric_heterogeneous_protocol = pulse_simulator
    small.run_gp(3)
    assert all(step["objective"] is None for step in small.history)
    larger = evaluator(tmp_path, max_horizon=128)
    larger.simulator.asymmetric_heterogeneous_protocol = pulse_simulator
    larger.run_gp(4)
    recoveries = [step for step in larger.history if step.get("kind") == "recovery"]
    assert recoveries and all(step["objective"] == 0.0 for step in recoveries)
    replay = evaluator(tmp_path, max_horizon=128)
    replay.run_gp(4)
    assert replay.new_evaluations == 0


def test_five_node_gp_and_brute_force_share_the_same_physical_search_space(tmp_path):
    summary = run_search(
        fast_scenario(nodes=5), NumericalPolicy(initial_horizon=32), tmp_path,
        optimizer="both", max_dists=0, cutoffs=(4, 16), shots=8,
        initial_points=3, max_horizon=4096,
    )
    reference = summary["brute_force"]
    assert reference["expected"] == reference["complete"] == 15  # five trees * three policies
    assert reference["search_complete"]
    assert 0 < summary["gp"]["best"]["key_rate"] <= reference["best"]["key_rate"] * (1 + 1e-10)
    assert summary["gp_no_cutoff"]["complete"] > 0


def test_partial_enumeration_does_not_report_an_optimality_gap(tmp_path):
    summary = run_search(
        fast_scenario(nodes=5), NumericalPolicy(initial_horizon=32), tmp_path,
        optimizer="both", max_dists=0, cutoffs=(4, 16), shots=1,
        initial_points=2, max_horizon=4096, max_evaluations=2,
    )
    assert summary["gp"]["best"] is not None
    assert not summary["comparison"]["reference_complete"]
    assert summary["comparison"]["gp_to_bf_ratio"] is None
    assert summary["comparison"]["absolute_gap"] is None


def test_experiment_scope_and_dry_run(tmp_path):
    cases = five_node_cases()
    assert len(cases) == 50
    assert {case.scenario.nodes for case in cases} == {5}
    assert {case.group for case in cases} == {"qcnc", "fidelity", "noise-grid", "large-noise", "noise"}
    for case in cases:
        params = case.scenario.parameters()
        assert params["distillation_strategy"] == "dejmps"
        assert params["bell_outcomes"] == "all_corrected"
        assert params["cut_type"] == "memory_time"
        assert case.scenario.classical_communication
    assert len(noise_cases(fast_scenario(nodes=5), smoke=True)) == 5
    main(["--smoke", "--dry-run", "--out-dir", str(tmp_path)])
    assert len(json.loads((tmp_path / "plan.json").read_text())["cases"]) == 5
    assert not list(tmp_path.glob("*/evaluations/*.json"))


def test_metropolitan_scenarios_match_the_link_table_and_node_lifetimes():
    cases = metropolitan_cases()
    assert len({case.label for case in cases}) == len(cases) == 24
    assert {case.scenario.fidelity for case in cases} == {0.97, 0.99}
    for case in cases:
        hardware = case.hardware
        length = hardware["link_length_km"]
        assert hardware["channel_loss_db"] == {5: 1.50, 10: 2.80, 20: 5.40}[length]
        slot = hardware["slot_seconds"]
        assert slot == pytest.approx({5: 35e-6, 10: 60e-6, 20: 110e-6}[length])
        parameters = case.scenario.parameters()
        relaxation = np.asarray(parameters["amplitude_damping_rate"])
        transverse = np.asarray(parameters["pauli_mode_decay_rates"])[:, 0]
        assert_allclose(slot / relaxation, hardware["t1_seconds"])
        assert_allclose(slot / (transverse + relaxation / 2), hardware["t2_seconds"])
    baseline = next(case for case in cases if case.label == "metro_5km_f97_uniform")
    assert baseline.scenario.p_gen == pytest.approx(0.0036792872464402613)
    weak_middle = next(case for case in cases if case.label == "metro_5km_f97_weak_middle")
    assert weak_middle.hardware["t1_seconds"] == (2.4, 2.4, 1.2, 2.4, 2.4)
    assert weak_middle.hardware["t2_seconds"] == (1.71, 1.71, 0.855, 1.71, 1.71)


def test_metropolitan_plan_keeps_the_brute_force_and_grid_bo_cutoffs_matched(tmp_path):
    common = ["--preset", "metropolitan", "--case", "metro_5km_f97_uniform", "--dry-run"]
    plans = {}
    for name, flags in (
        ("bf", []),
        ("grid", ["--optimizer", "both"]),
        ("free", ["--gp-cutoff-search", "free"]),
    ):
        directory = tmp_path / name
        main([*common, "--out-dir", str(directory), *flags])
        plans[name] = json.loads((directory / "plan.json").read_text())["cases"][0]
    assert plans["bf"]["optimizer"] == "bf"
    assert plans["grid"]["optimizer"] == "both"
    assert plans["bf"]["cutoffs"] == plans["grid"]["cutoffs"]
    assert plans["bf"]["brute_force_candidates"] == plans["grid"]["brute_force_candidates"] == 6400
    assert plans["free"]["optimizer"] == "gp"
    assert plans["free"]["free_cutoff_bounds"] == [1, plans["grid"]["cutoffs"][-1]]


def test_liu_negativity_uses_full_state_and_accounts_for_final_retries(tmp_path):
    from src.core.pauli_adc.state import matrix_to_coordinates
    from src.scripts.gp_trapped_ion import ion_reference
    from src.scripts.gp_trapped_ion_negativity import LiuNegativityEvaluator, negativity

    # An entangled X-state with target Bell fidelity below one half.
    rho = np.diag([.2, .6, 0, .2])
    rho[0, 3] = rho[3, 0] = .2
    assert negativity(matrix_to_coordinates(rho)) == pytest.approx((np.hypot(.6, .4) - .6) / 2)
    scenario = replace(ion_reference(.005), nodes=3, p_gen=.4)
    run = LiuNegativityEvaluator(scenario, NumericalPolicy(), tmp_path, cutoffs=(2, 8))
    for protocol in (("s0",), ("s0", "d1"), ("d0", "s0")):
        params = dict(run.parameters, protocol=protocol, mt_cut=2, t_trunc=2048)
        pmf, states = run.simulator.asymmetric_heterogeneous_protocol(params, 2)
        assert pmf.sum() == pytest.approx(1)
        direct = physical_metrics(pmf, states)
        metrics = run.evaluate_metrics(params)
        avg = np.sum(pmf[:, None] * states, axis=0) / pmf.sum()
        assert metrics["mean_time"] == pytest.approx(direct["mean_time"])
        assert metrics[run.score_field] == pytest.approx(negativity(avg) / (.005 * direct["mean_time"]))
