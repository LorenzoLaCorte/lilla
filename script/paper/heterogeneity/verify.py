"""Check the archived heterogeneous-chain results behind Fig. localized-heterogeneity."""
import pandas as pd

from script.paper import DATA
from script.paper.checks import Report

report = Report("Heterogeneity")
winners = pd.read_csv(DATA / "heterogeneity/winners.csv").set_index("case")
candidates = pd.read_csv(DATA / "heterogeneity/candidates.csv")
for case, rate, converged in (("slow-link", 0.850, 6558), ("low-fidelity-link", 4.800, 10921)):
    rows = candidates[candidates.case == case]
    done = rows[rows.status == "complete"]
    report.check(f"{case}: 10,935 trees evaluated, {converged:,} converged", len(rows) == 10935 and len(done) == converged)
    report.close(f"{case}: highest converged SKR (bits/s)", done.skr_bps.max(), rate)
    report.check(f"{case}: archived winner is the highest converged tree",
                 winners.protocol[case] == done.loc[done.skr_bps.idxmax(), "protocol"])
swaps = candidates[(candidates.case == "slow-link") & ~candidates.protocol.str.contains("d")]
report.check("slow-link: all five swap-only trees converge to zero SKR",
             len(swaps) == 5 and (swaps.status == "complete").all() and (swaps.skr_bps == 0).all())
report.finish()
