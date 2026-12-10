# Efficient evaluation of quantum repeater protocols under non-unital memory noise

Lilla extends the deterministic cutoff evaluator of [Li, Coopmans & Elkouss (TQE 2021)](https://doi.org/10.1109/TQE.2021.3099003) and the heterogeneous protocol-tree search of [La Corte et al. (QCNC 2025)](https://doi.org/10.1109/QCNC64685.2025.00029). This work uses six real Pauli–Fourier coordinates to represent real X states and retain the population shifts due to amplitude damping. It evaluates swap–distill trees with readiness cutoffs, node-specific memory noise and classical signalling delays.

The manuscript is being prepared for the *Towards Large-scale Quantum Networks* collection in *npj Quantum Information*. [Publisher collection](https://www.nature.com/collections/aahafehfad)

## Setup

From the repository root, use Python 3.10 and install the pinned dependencies.

```sh
python3.10 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the manuscript

Run the commands below from the repository root. [`script/paper/`](script/paper) contains the study and plot entry points. [`script/paper/reference/`](script/paper/reference) contains the saved numerical inputs for the manuscript figures and table. The commands use this checkout alone. New output goes under the ignored `results/paper/` directory.

### Regenerate the figures

```sh
python -m script.paper.plot_chain_runtime
python -m script.paper.plot_policy_regimes
python -m script.paper.plot_purification
python -m script.paper.plot_validation
```

Each command accepts `--output-dir`. The defaults produce these PDFs in `results/paper/figures/`.

| Manuscript label | PDF | Input |
| --- | --- | --- |
| `fig:chain-runtime` | `computation_time.pdf` | [Saved timing samples](script/paper/reference/runtime/computation_time.csv) |
| `fig:metro-regimes` | `metropolitan-policy-regimes.pdf` | [300-proposal memory and generation sweeps and matched-cutoff audit](script/paper/reference/metropolitan) |
| `fig:ion-regimes` | `ion-policy-regimes.pdf` | [100-proposal memory and generation sweeps](script/paper/reference/ion) |
| `fig:purification` | `purification-comparison.pdf` | One-round analytical comparison at input Bell fidelity 0.75 |
| `fig:validation` | `validation.pdf` | Heterogeneous three-node swap–distill protocol, dense-state Monte Carlo with 250,000 trials and seed 18742 |

The policy plotter also exports the best converged result for each intervention class at every hardware point. The runtime plot reproduces the original measurements from CSV. The validation script recomputes the deterministic and Monte Carlo results and prints their numerical differences. The protocol diagrams (`fig:binary_tree_notation` and `fig:metro-scaling-search`) are TikZ figures in the manuscript TeX.

The current purification PDF and the migrated script show DEJMPS, the unrotated check and Werner BBPSSW. The manuscript caption also describes an ideal reordered curve, which is absent from the current PDF.

### Rerun the numerical studies

```sh
python -m script.paper.benchmark_scaling --max-horizon 16777216
python -m script.paper.run_metropolitan_damping --beta 2
python -m script.paper.run_metropolitan_interplay_40km --gp-shots 300
python -m script.paper.run_trapped_ion_single_photon --gp-shots 100
```

| Study | Design and outputs |
| --- | --- |
| Runtime | Median of three evaluations per backend at each covered nested chain size. Swap probabilities are 0.2, 0.5 and 0.9, and both backends use a common horizon covering at least 99% of the delivery probability. See the [original measurements and settings](script/paper/reference/runtime/computation_time.json) for the actual covered cases. Fresh wall-clock measurements depend on the machine. CSV and JSON go to `results/paper/runtime/`. |
| Fixed transverse lifetime | Four 10-km optimistic links, 50 µs slots, no cutoff, and \(T_2=1.71\) s in both regimes. With damping, \(T_1=2.4\) s. The run enumerates 10,935 trees per regime, with up to two distillation rounds per vertex. It exports `candidates.csv`, `winners.csv` and `matched-protocols.csv` under `results/paper/damping/`. The [matched protocol rows](script/paper/reference/damping/matched-protocols.csv) supply the rates, mean delivery times and secret fractions in `tab:metro-scaling`. The [winners](script/paper/reference/damping/winners.csv) give the two trees in `fig:metro-scaling-search`. |
| Optimistic policy regimes | Four 10-km links and 50 µs slots. The two panels vary lifetimes and generation separately at eight source fidelities (0.85 through 0.99) and multipliers 1, 4, 16, 64 and 256. The objective is BBM92 secret-key rate and the search allows one DEJMPS round per vertex. The driver writes `sweep.csv`, `memory/sweep.csv`, winner summaries and the matched-cutoff audit under `results/paper/metropolitan/`. The audit checks all no-cutoff trees at the 1× and 4× lifetime settings and refines cutoffs for leading trees. |
| Trapped-ion policy regimes | Four 10-km links and 5 ms bins. The Liu single-photon source sets \(F_0=1-\alpha\), with \(\alpha\) running from 0.01 to 0.15 in steps of 0.02. The lifetime and generation panels use multipliers 1, 4, 16, 64 and 256, with a reference generation rate of 0.327 per second per span. The objective is negativity of the average delivered state divided by mean delivery time. The driver exports the two sweeps, winner summaries, model settings and [the stage trace at \(\alpha=0.025\)](script/paper/reference/ion/stage-trace.csv) under `results/paper/ion/`. |

The three hardware drivers support `--plan` to print their configurations without evaluating protocols. Full runs can take substantial time and memory. Reuse the same output directory and parameters to continue a checkpointed run. For a fresh comparison, choose a new output directory. Use `--max-level 2 --p-swap 0.9` for a short timing check.

To render the results of a fresh run, pass the new CSV and sweep directories to the plotters.

```sh
python -m script.paper.plot_chain_runtime results/paper/runtime/computation_time.csv --output-dir results/paper/rerun-figures
python -m script.paper.plot_policy_regimes \
  --metropolitan-sweep results/paper/metropolitan \
  --ion-sweep results/paper/ion \
  --output-dir results/paper/rerun-figures
```

### Reference data provenance

The fixed-lifetime table uses the saved `metropolitan-damping-40km-50us-deterministic-beta2` export. The optimistic heatmap uses `metropolitan-interplay-40km-50us-deterministic-300shots`, including refinement candidates. The ion heatmap and stage trace use `trapped-ion-interplay-40km-liu-single-photon`. These exports originated in the manuscript checkout’s `build/` directory. The saved [matched controls](script/paper/reference/matched-controls.json) record supplementary spot checks from `policy-matched-controls-300shots`. The [runtime checkpoint](script/paper/reference/runtime/computation_time.json) originated in the code checkout’s historical benchmark directory and includes environment and per-case parameters.

## Simulator and earlier studies

- [`src/core/`](src/core) contains the deterministic evaluator, state backends and retry solver.
- [`docs/gp_x_state.md`](docs/gp_x_state.md) describes the general joint protocol and cutoff search.
- The development checkout keeps earlier QCNC outputs, exploratory drivers, and previous results under the ignored `backup/` directory. `backup/README.md` preserves the earlier commands and directory layout.
