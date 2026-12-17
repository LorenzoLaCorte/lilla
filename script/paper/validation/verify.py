"""Check the factorized evaluator against the direct sum and the density-matrix Monte Carlo (Fig. validation)."""
import numpy as np

from script.paper.checks import Report
from .run import SEED, TRIALS, dense_distillation_table, deterministic_output, sample_deliveries, sample_statistics

report = Report("Validation")
exact, direct = deterministic_output(efficient=True), deterministic_output(efficient=False)
report.check("factorized and direct evaluations agree to 1e-12", np.max(np.abs(exact - direct)) < 1e-12)
elapsed, moments = sample_deliveries(np.random.default_rng(SEED), dense_distillation_table())
means, _ = sample_statistics(elapsed, moments)
difference = np.max(np.abs(exact[:, 0] - means[:, 0]))
report.close(f"largest per-bin delivery difference over {TRIALS:,} trials", difference, 6.9e-4, rel=0.01)
report.check("retained delivery probability above 0.99999", exact[:, 0].sum() > 0.99999)
report.finish()
