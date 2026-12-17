"""Check the archived final search behind Figs. metro-regimes and ion-regimes and Supplementary Section S7."""
import json

import pandas as pd

from script.paper import DATA
from script.paper.checks import Report

root = DATA / "optimization/final"
report = Report("Optimization")
policy = json.loads((root / "screening.json").read_text())
report.check("validation policy: 99.9% coverage, horizon cap 2^18",
             policy["validation_coverage"] == 0.999 and policy["validation_cap"] == 2**18)
for name, settings in (("metropolitan", 72), ("ion-calibrated", 64)):
    index = pd.read_csv(root / name / "index.csv")
    report.check(f"{name}: {settings} hardware settings, 1,000 proposals each",
                 len(index) == settings and (index.proposals == 1000).all())
    best = covered = True
    evaluations = converged = 0
    for row in index.itertuples():
        rows = pd.read_csv(root / name / "settings" / row.folder / "validated.csv")
        done = rows[rows.status == "complete"]
        evaluations, converged = evaluations + len(rows), converged + len(done)
        best &= abs(done[row.metric].max() - row.best_score) <= 1e-9 * abs(row.best_score)
        covered &= bool((done.coverage >= 0.999).all() and (done.previous_coverage >= 0.999).all()
                        and (done.horizon <= 2**18).all())
    report.check(f"{name}: reported rate is the highest validated rate at every setting", best)
    report.check(f"{name}: validated evaluations reach 99.9% coverage at both horizons within the cap", covered,
                 f"{converged:,} of {evaluations:,} converged")
    effects = pd.read_csv(root / "matched" / f"{name}-effects.csv").set_index("folder")
    reported = index.set_index("folder").best_score.reindex(effects.index)
    same = len(effects) == settings and ((effects.R11 - reported).abs() <= 1e-8 * effects.R11.abs()).all()
    report.check(f"{name}: matched removals start from the reported protocol", bool(same))
    variants = pd.read_csv(root / "matched" / f"{name}-variants.csv")
    report.check(f"{name}: all matched-removal evaluations converged", (variants.status == "complete").all())

m = pd.read_csv(root / "matched/metropolitan-effects.csv")
low = m[m.fidelity_in <= 0.95]
report.check("optimistic model: zero SKR without distillation at the 54 settings with F0 <= 0.95",
             len(low) == 54 and (low.R01 == 0).all() and (low.R11 > 0).all())
loss = 1 - m.R10 / m.R11
report.check("optimistic model: removing the cutoff costs more than 1% only at reference lifetimes and F0 <= 0.91",
             set(zip(m[loss > .01].fidelity_in, m[loss > .01].memory_multiplier, m[loss > .01].speed))
             == {(f, 1.0, 1) for f in (0.85, 0.87, 0.89, 0.91)})
i = pd.read_csv(root / "matched/ion-calibrated-effects.csv")
both = i[(i.R11 > 0) & (i.R10 <= 0) & (i.R01 <= 0)]
report.check("trapped-ion model: both mechanisms needed at 17 settings, 12 of them above 1e-11 per second",
             len(both) == 17 and (both.R11 > 1e-11).sum() == 12)
report.finish()
