"""Check the archived damping results: Fig. 3, Supplementary Table S1, Supplementary Section S6.

With --recompute, the two winning trees are re-evaluated in both regimes (a few seconds).
"""
import argparse
import glob
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from script.paper import DATA
from script.paper.checks import Report

A = ["d0", "d1", "s0", "d2", "d3", "s2", "d1", "d3", "s1"]
B = ["s0", "s2", "d1", "d3", "s1", "d3"]
C = ["s0", "s2", "s1", "d3", "d3"]
T2 = 1.71
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--recompute", action="store_true")
args = parser.parse_args()
root = DATA / "damping"
report = Report("Damping")

winners = pd.read_csv(root / "enumeration/winners.csv").set_index("regime")
candidates = pd.read_csv(root / "enumeration/candidates.csv")
for regime, tree, rate in (("with-ad", B, 7.300), ("without-ad", A, 10.060)):
    rows = candidates[candidates.regime == regime]
    report.check(f"{regime}: all 10,935 trees converged", len(rows) == 10935 and (rows.status == "complete").all())
    best = rows.loc[rows.skr_bps.idxmax()]
    report.check(f"{regime}: optimal tree", json.loads(best.protocol) == tree == json.loads(winners.protocol[regime]))
    report.close(f"{regime}: optimal SKR (bits/s)", best.skr_bps, rate)
early = candidates[(candidates.regime == "with-ad") & (candidates.protocol == json.dumps(A))].skr_bps.iloc[0]
report.close("tree a with amplitude damping (bits/s)", early, 6.831)

frames = {Path(f).stem[3:]: pd.read_csv(f) for f in glob.glob(str(root / "t1-sweep/candidates-429/t1-*.csv"))}
report.check("T1 sweep: 23 values, 429 converged trees each",
             len(frames) == 23 and all(len(d) == 429 and (d.status == "complete").all() for d in frames.values()))
curve = pd.DataFrame([dict(x=0.0 if t == "inf" else T2 / float(t), best=d.skr_bps.max(),
                           **{k: d[d.protocol == json.dumps(p)].skr_bps.iloc[0] for k, p in (("a", A), ("b", B), ("c", C))},
                           swap=d[d.protocol == json.dumps(["s0", "s2", "s1"])].skr_bps.iloc[0])
                      for t, d in frames.items()]).sort_values("x").reset_index(drop=True)


def crossing(u, v):
    d = (curve[u] - curve[v]).to_numpy()
    i = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0][0]
    return T2 / (curve.x[i] + (curve.x[i + 1] - curve.x[i]) * d[i] / (d[i] - d[i + 1]))


report.check("T1 sweep: the optimum is always tree a, b or c",
             np.allclose(curve.best, curve[["a", "b", "c"]].max(axis=1), rtol=1e-9))
report.close("tree a to tree b at T1 (s)", crossing("a", "b"), 4.4, rel=0.02)
report.close("tree b to tree c at T1 (s)", crossing("b", "c"), 1.0, rel=0.03)
report.close("highest SKR at pure dephasing (bits/s)", curve.best.iloc[0], 10.06, rel=1e-3)
report.close("highest SKR at T2/T1 = 2 (bits/s)", curve.best.iloc[-1], 4.82, rel=2e-3)
report.check("nested swapping alone yields zero SKR for T1 <= 1.0 s", (curve.swap[curve.x >= T2 / 1.0 - 1e-9] == 0).all())
for file in sorted(glob.glob(str(root / "t1-sweep/full/t1-*.csv"))):
    full, name = pd.read_csv(file), Path(file).stem[3:]
    same = full.loc[full.skr_bps.idxmax(), "protocol"] == frames[name].loc[frames[name].skr_bps.idxmax(), "protocol"]
    report.check(f"T1 = {name} s: full enumeration of 10,935 trees converges and confirms the optimum",
                 len(full) == 10935 and (full.status == "complete").all() and same)

twirl = json.loads((root / "twirl/summary.json").read_text())
report.check("Pauli twirl: all 10,935 trees converged and tree b is optimal",
             twirl["proxy_converged"] == 10935 and twirl["proxy_tree"] == B)
report.close("Pauli twirl: optimal SKR (bits/s)", twirl["proxy_predicted_skr_bps"], 7.280)

if args.recompute:
    from .run import evaluate_protocols, memory_regimes
    with tempfile.TemporaryDirectory() as tmp:
        for regime, hardware in memory_regimes().items():
            rows = evaluate_protocols(regime, hardware, Path(tmp) / regime, 2, 2**18, [tuple(A), tuple(B)])
            for row in (rows.values() if isinstance(rows, dict) else rows):
                saved = candidates[(candidates.regime == regime) & (candidates.protocol == row["protocol"])].iloc[0]
                report.close(f"recomputed {regime} tree {'a' if json.loads(row['protocol']) == A else 'b'} (bits/s)",
                             row["skr_bps"], saved.skr_bps, rel=1e-9)
report.finish()
