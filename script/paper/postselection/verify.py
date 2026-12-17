"""Check the archived postselection enumeration (Fig. 7) and the swap-direction comparison (Supplementary Table S2)."""
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from script.paper import DATA
from script.paper.checks import Report
from . import direction

report = Report("Postselection")
d = pd.read_csv(DATA / "postselection/schedules.csv.gz")
report.check("219,780 protocols evaluated, all converged", len(d) == 219780 and (d.status == "complete").all())
report.check("1,628 cutoff choices (0 to 9,995 ms and unrestricted)", d.cutoff_ms.nunique(dropna=False) == 1628)
report.check("horizons within 2^20 bins", d.horizon.max() <= 2**20)
sites = d[["B", "C", "D"]]
everything = d[(sites == "all_corrected").all(axis=1)]
report.check("accepting all outcomes gives zero negativity for every tree and cutoff",
             len(everything) == 8140 and (everything.negativity_per_second <= 0).all())
report.check("122 protocols deliver an entangled average state", (d.negativity_per_second > 0).sum() == 122)
best = d.loc[d.negativity_per_second.idxmax()]
report.check("best protocol swaps D, C, B and accepts only Phi at each swap with a 30-ms cutoff",
             json.loads(best.tree) == ["s2", "s1", "s0"] and (best[["B", "C", "D"]] == "phi_pair").all()
             and float(best.cutoff_ms) == 30)
report.close("its negativity per second", best.negativity_per_second, 6.197e-7)
report.close("its mean delivery time (h)", best.mean_seconds / 3600, 3.77, rel=2e-3)
report.close("its negativity", best.negativity, 0.00841, rel=2e-3)
same = d[(d.tree == best.tree) & (d.cutoff_ms == best.cutoff_ms) & (sites == "all_corrected").all(axis=1)].iloc[0]
report.close("same tree and cutoff with all outcomes: mean delivery time (min)", same.mean_seconds / 60, 27.1, rel=2e-3)

# Supplementary Table S2, in units of 1e-7 per second. The comparison takes a few seconds, so it is recomputed.
TABLE = {
    "Original error (|01>)": (6.197, 5.783, 5.641, 5.467, 5.147),
    "Reversed error (|10>)": (4.197, 4.291, 4.588, 4.464, 4.640),
    "Symmetric correction noise": (5.333, 5.034, 5.058, 4.784, 4.572),
    "No population shift": (4.990, 4.827, 4.947, 4.742, 4.655),
    "Both changes": (4.733, 4.696, 4.892, 4.696, 4.733),
}
archive = pd.read_csv(DATA / "postselection/direction.csv")
report.check("swap direction: 25 archived evaluations, all converged",
             len(archive) == 25 and (archive.status == "complete").all())
logging.disable(logging.WARNING)
with tempfile.TemporaryDirectory() as tmp:
    fresh = pd.DataFrame(direction.run(Path(tmp), 2**20))
for model, expected in TABLE.items():
    saved = archive[archive.model == model].negativity_per_second.to_numpy()
    again = fresh[fresh.model == model].negativity_per_second.to_numpy()
    report.check(f"swap direction, {model}: archive matches Table S2 and the recomputation",
                 np.allclose(1e7 * saved, expected, atol=6e-4) and np.allclose(saved, again, rtol=1e-9))
report.finish()
