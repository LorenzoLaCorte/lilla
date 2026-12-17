# Lilla

Code and data for the paper *Efficient evaluation of quantum repeater chains under amplitude damping noise*.

Lilla computes the delivery-time distribution and the average delivered state of a repeater protocol built from entanglement generation, swapping, DEJMPS distillation and cutoffs. Links are real X states, so memories can have amplitude damping as well as Pauli noise. Nodes and links can differ, and classical signalling delays are included. The evaluator builds on the algorithm of [Li, Coopmans and Elkouss](https://doi.org/10.1109/TQE.2021.3099003) and the protocol search on [La Corte et al.](https://doi.org/10.1109/QCNC64685.2025.00029)

## Install

Python 3.10 is required.

```sh
python3.10 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the paper

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md). It lists, for each figure and table, the command that reruns the calculation, the command that redraws the figure from the saved data, and the command that checks the saved data against the numbers in the paper.

To check everything at once (about a minute):

```sh
for e in validation scalability damping heterogeneity optimization postselection; do
  python -m script.paper.$e.verify || break
done
```

## Contents

| Path | Contents |
| --- | --- |
| `src/core/` | Evaluator, state representations and the retry solver |
| `src/optimization/` | Bayesian search over swap order, distillation placement and cutoff |
| `script/paper/` | One folder per experiment in the paper |
| `data/paper/` | Saved results for each experiment |
| `docs/gp_x_state.md` | How to run the search on other chains |
| `tutorial.ipynb` | Introduction to the evaluator |

Run the tests with `python -m pytest src/tests`.

## License

Apache License 2.0. See [LICENSE](LICENSE).

## Development notes

The sections below document exploratory studies in `script/auxiliary/`. They are not needed to reproduce the manuscript.

### Auxiliary historical trapped-ion follow-up at α = 0.15

```sh
python -m script.auxiliary.audit_ion_alpha_015
python -m script.auxiliary.audit_ion_alpha_015 --placements --workers 2
python -m script.auxiliary.audit_ion_alpha_015 --higher-horizon --workers 3
python -m script.auxiliary.audit_ion_alpha_015 --long-cutoffs --workers 1
python -m script.auxiliary.audit_ion_alpha_015 --export-followup results/paper/ion-300shots
python -m script.paper.plot_policy_regimes --ion-sweep results/paper/ion-300shots
```

The first command transfers DEJMPS trees between all nine distinct hardware points at α = 0.15, checks all five swap-only orders on a cutoff grid and refines promising finite cutoffs. The second checks additional balanced DEJMPS placements at the two 16× points. The third increases the input horizon cap to 2¹⁹ for three promising unresolved candidates. The long-cutoff check tests the winning six-placement DEJMPS tree at 256× memory lifetimes with uniform cutoffs up to 200 s, including 5-ms steps near 27.675 s. Each audit uses a copy of the `ion-300shots` checkpoints and writes `summary.csv` and per-point candidate exports in its own directory under `results/paper/`. The export command combines them into `followup.csv` and `memory/followup.csv`. The figure ranks these candidates together with those from the 300-proposal sweeps.

## Simulator and earlier studies

- [`src/core/`](src/core) contains the deterministic evaluator, state backends and retry solver.
- [`docs/gp_x_state.md`](docs/gp_x_state.md) describes the general joint protocol and cutoff search.
- The development checkout keeps earlier QCNC outputs, exploratory drivers, and previous results under the ignored `backup/` directory. `backup/README.md` preserves the earlier commands and directory layout.

## Stage A* on all swap-only trees

For the smaller pilot, run `python -m script.paper.run_ion_stage_a_star --workers 6` for the 10% excitation point.
The study combines five trees with all 27 site schedules and ten global cutoff
choices (15 to 55 ms in 5-ms steps and unrestricted waiting). It writes
`schedules.csv`, `summary.json`, settings and checkpoints under
`results/paper/ion-stage-a-star/`. Rerun in the same directory to resume.
Use `--plan` to inspect the configuration or `--max-horizon` to raise the
default cap of 1,048,576 bins.

At a finite cutoff C, the last bin of an H-bin intermediate distribution
holds the probability of arrival at or after H−1. A partner arriving by
H−2−C triggers an abort for every such late arrival. All other outcomes
involving the last bin finish outside the retained prefix because signalling
takes at least one bin. For the final swap in an unbalanced tree, we retain
elementary arrivals through H−2−C and charge the full late-partner probability
to aborts. The omitted elementary probability is (1−p_gen)^(H−2−C).
We require it to be at most 10⁻¹⁸ at both horizons used for convergence.
Coverage here measures represented pairs including those known aborts.
Balanced final swaps and unrestricted cases use the usual input coverage.

To extend Stage A* to the union of cutoff choices attempted in both
calibrated ion grid panels, run

```sh
python -m script.paper.run_ion_stage_a_star --grid-cutoffs --workers 6 --max-horizon 2097152
```

The hardware stays at 10% excitation. The two reference CSVs supply 1,627
distinct finite cutoffs and unrestricted waiting. This gives 219,780 cases
including the original Figure 6 controls. Checkpoints are grouped in batches
of up to 32 cutoff choices in `results/paper/ion-stage-a-star-grid/`.

## Auxiliary trapped-ion postselection with fixed protocols

```sh
python -m script.auxiliary.run_ion_postselection --workers 4
```

For each of the 72 distinct hardware points, the runner freezes the highest-scoring converged tree and cutoff from the plotted sweeps and follow-ups. It uses the same tie rule as the figure's numerical scores. Each of the three physical swap sites B, C and D independently accepts all corrected outcomes, both Φ outcomes or both Ψ outcomes. Each schedule includes rejection and retry time. The all-outcome schedule must reproduce both the saved mean wait and negativity per second.

Rerun the command to resume. Use `--plan` to check the grid or `--check-baselines` to replay only the 72 controls. In `results/paper/ion-fixed-postselection/`, `schedules.csv` records all 1,944 attempts and `winners.csv` reports the best converged schedule per point. The shared 1× settings appear once. A zero baseline uses the figure's tie-broken tree, with a separate activation flag and no percentage gain. Check convergence counts before interpreting a maximum. Increase `--max-horizon` above 1048576 bins to retry unresolved tails.

## Localized heterogeneity experiment

```sh
python -m script.paper.run_optimistic_fault_controls --beta 2 --workers 1
```

This extends the prepared faulty-chain pilot to the same no-cutoff tree space as the fixed-lifetime comparison. The reference chain has four 10-km spans, 50 µs slots, deterministic swapping, source fidelity 0.970, and per-node lifetimes of 2.40 s and 1.71 s. The three fault cases change one part of the chain at a time. Span DE has one tenth of its normal generation probability or source fidelity 0.873, or node E has one tenth of both normal memory lifetimes.

The driver evaluates 10,935 trees per case at β=2 and writes to `results/paper/heterogeneity/beta-2/`. `winners.csv` records the best converged BBM92 rate and the convergence count in each case. `matched-protocols.csv` applies each winning tree, each best swap-only tree and balanced swapping to all four cases. It includes SKR, mean delivery time, secret fraction, fidelity and both basis error rates. `experiment.json` records the hardware settings and `candidates.csv` retains unresolved evaluations.

Use `--plan` to inspect the design or `--beta 0` for a five-tree, swap-only check. On macOS and Linux, `--workers` runs protocols within each hardware case in parallel. Resume from the same output directory using the same study settings. The worker count can change between invocations.

## Auxiliary scalar Werner approximation

```sh
python -m script.auxiliary.run_metropolitan_twirl --werner-backend --workers 4
```

The native `WernerState` backend uses one scalar per pair throughout generation, storage, swaps and recurrence distillation. The source has `w0 = (4 F0 - 1)/3 = 0.96`. Matching the initial fidelity slope gives a per-node decay rate of `(2/T2 + 1/T1)/3`. Both endpoints contribute, so the stored pair's exponential lifetime is 0.945622 s. The search keeps the Figure 3 signalling delays and checks the selected tree under the full model with DEJMPS.

Rerun the command to resume from `results/paper/metropolitan-werner-backend/`. The directory contains per-tree scores in `candidates.csv` and the realized selection loss in `summary.json`. Append `--pilot` for a separate four-tree check.

## Auxiliary matched-lifetime Pauli-twirl experiment

```sh
python -m script.auxiliary.run_metropolitan_twirl --workers 4
```

This comparison uses the same optimistic 40 km chain and the same 10,935 no-cutoff trees as Fig. 3 and Table 3. The proxy Pauli-twirls each composed local storage channel. For amplitude-damping rate κ and Pauli decay rates Γ, it retains the diagonal decay rates `Γ_X + κ/2`, `Γ_Y + κ/2`, and `Γ_Z + κ` and sets the population shift to zero. At the reference hardware this preserves the contractions corresponding to T₁ = 2.40 s and T₂ = 1.71 s. The pure-dephasing comparison has no longitudinal decay.

The driver reads the complete full-model and dephasing-only enumerations from the Table 3 reference data. It evaluates each tree under the proxy, then independently re-evaluates the proxy's chosen tree and the two Table 3 winners under the full model. `results/paper/metropolitan-twirl/matched-protocols.csv` reports the selected trees under all three models. `summary.json` records the proxy's predicted SKR, its realized full-model SKR, the loss in bits per second and percent, and the convergence counts. `candidates.csv` retains the per-tree scores and proxy convergence status.

Use `--plan` to preview the configuration and `--pilot` to check the four reference placements. Repeat the full command to resume. The checkpoint shards stay fixed when the worker count changes.

To evaluate all 10,935 trees with full storage noise and an ideal bilateral Pauli twirl after each successful operation, run

```sh
python -m script.auxiliary.run_metropolitan_twirl --twirl-after-operations --workers 4
```

This variant applies the twirl after heralding, with zero additional delay. Its outputs and checkpoints are under `results/paper/metropolitan-output-twirl/`.

For a Φ⁺-preserving Werner twirl after every successful swap and DEJMPS round, including the terminal operation, run

```bash
python -m script.auxiliary.run_metropolitan_twirl --werner-after-operations --workers 4
```

This uses full storage noise during waiting and signalling and equalizes the three non-target Bell weights at zero additional time cost. The exhaustive search re-scores its selected tree under full dynamics without twirling. Outputs and resumable checkpoints are in `results/paper/metropolitan-werner-output-twirl/`. Rerun the same command to resume.
