"""Check the archived runtime measurements behind Fig. chain-runtime."""
import pandas as pd

from script.paper import DATA
from script.paper.checks import Report

report = Report("Scalability")
d = pd.read_csv(DATA / "scalability/computation_time.csv")
t = d.pivot(index=["p_swap", "nodes"], columns="backend", values="median_seconds")
ratio = t["X-state"] / t["Werner"]
report.close("smallest X-state/Werner runtime ratio", ratio.min(), 2.53, rel=2e-3)
report.close("largest X-state/Werner runtime ratio", ratio.max(), 4.65, rel=2e-3)
report.close("X-state median at 513 nodes, p_swap = 0.5 (s)", t.loc[(0.5, 513), "X-state"], 31.7, rel=2e-3)
report.close("Werner median at 513 nodes, p_swap = 0.5 (s)", t.loc[(0.5, 513), "Werner"], 8.13, rel=2e-3)
row = d[(d.p_swap == 0.5) & (d.nodes == 513)]
report.check("horizon of 2^22 bins at 513 nodes, p_swap = 0.5", set(row.horizon) == {2**22})
report.check("both backends cover at least 99% of the delivery probability", d.coverage.min() >= 0.99)
report.finish()
