"""SKR of the three winning swap-distill trees as T1 varies at fixed T2 = 1.71 s (optimistic model, four 10-km segments)."""
import argparse, glob, json
from pathlib import Path
import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np, pandas as pd

from script.paper import DATA, FIGURES

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", nargs="?", type=Path, default=DATA / "damping/t1-sweep/candidates-429")
parser.add_argument("--output-dir", type=Path, default=FIGURES)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)

T2 = 1.71
TREES = {"a": ["d0","d1","s0","d2","d3","s2","d1","d3","s1"], "b": ["s0","s2","d1","d3","s1","d3"],
         "c": ["s0","s2","s1","d3","d3"], "swap": ["s0","s2","s1"]}
LABEL = {"a": "Tree a: elementary and intermediate links", "b": "Tree b: intermediate and end-to-end links",
         "c": "Tree c: end-to-end link, two rounds", "swap": "Nested swapping only"}
rows = []
for f in glob.glob(str(args.source / "t1-*.csv")):
    d = pd.read_csv(f, dtype={"t1": str}); t = d.t1.iloc[0]; c = d[d.status == "complete"]
    row = dict(x=0.0 if t == "inf" else T2 / float(t), best=c.skr_bps.max(), winner=c.loc[c.skr_bps.idxmax(), "protocol"])
    for k, p in TREES.items():
        row[k] = c[c.protocol == json.dumps(p)].skr_bps.iloc[0]
    rows.append(row)
r = pd.DataFrame(rows).sort_values("x").reset_index(drop=True)
def cross(u, v):
    d = (r[u] - r[v]).to_numpy(); i = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0][0]
    return r.x[i] + (r.x[i + 1] - r.x[i]) * d[i] / (d[i] - d[i + 1])
xab, xbc = cross("a", "b"), cross("b", "c")
print("a->b at T2/T1 = %.3f (T1 = %.2f s); b->c at T2/T1 = %.3f (T1 = %.2f s)" % (xab, T2 / xab, xbc, T2 / xbc))
print(r.to_string(float_format=lambda v: f"{v:.4g}"))
assert all(abs(r.best - r[["a", "b", "c"]].max(axis=1)) < 1e-9)
INK = "#263741"; col = dict(a="#1d6fa3", b="#2a9d8f", c="#c8553d", swap="#8a949b")
with mpl.rc_context({"font.size": 8, "pdf.fonttype": 42, "axes.edgecolor": INK, "axes.linewidth": .6}):
    fig = Figure(figsize=(3.4, 3.35), layout="constrained"); ax = fig.add_subplot()
    for lo, hi, k in ((0, xab, "a"), (xab, xbc, "b"), (xbc, 2, "c")):
        ax.axvspan(lo, hi, color=col[k], alpha=.09, lw=0)
        ax.text((lo + hi) / 2, 10.75, k, ha="center", va="center", fontsize=9, fontweight="bold", color=col[k])
    for k in ("a", "b", "c", "swap"):
        ax.plot(r.x, r[k], color=col[k], lw=1.3, ls="--" if k == "swap" else "-", marker="o", ms=2.2, label=LABEL[k])
    ref = T2 / 2.40
    ax.axvline(ref, color=INK, lw=.6, ls=":"); ax.text(ref + .025, 2.6, r"$T_1=2.40$ s", fontsize=7, color=INK, rotation=90, va="bottom")
    ax.set_xlim(0, 2); ax.set_ylim(0, 11.3)
    ax.set_xlabel(r"$T_2/T_1$  (0: pure dephasing;  2: relaxation only)"); ax.set_ylabel("BBM92 secret-key rate (bits/s)")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=7, loc="outside lower center", ncols=1, handlelength=1.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.output_dir / "t1-crossover.pdf", metadata={"CreationDate": None})
r.to_csv(args.output_dir / "t1-crossover.csv", index=False)
