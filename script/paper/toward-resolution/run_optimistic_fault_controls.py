"""Replay the beta=2 fault comparison, excluding the auxiliary memory fault."""
from functools import lru_cache

from script.paper.run_optimistic_fault_controls import FaultEvaluator, scenarios
from src.optimization.gp_asymmetric_x_state import NumericalPolicy
from .replay import replay


def evaluator(case, directory, cap, *, coverage=.99):
    run = FaultEvaluator(
        scenarios()[case], NumericalPolicy(coverage=coverage, initial_horizon=2**18), directory,
        max_dists=2, cutoffs=(0,), max_horizon=cap, retry_errors=True,
    )
    run.input_distribution = lru_cache(maxsize=2)(run._input_distribution)
    return run


if __name__ == "__main__":
    replay("heterogeneity", evaluator)
