# Main-text evidence and convergence

This map follows the active inputs of lilla-paper/main.tex on 15 December 2026. The baseline counts below describe the saved paper candidates before any retries. Paths in the evidence column are relative to [reference](../reference).

| Main-text result | Producer and evidence | Baseline audit |
| --- | --- | --- |
| Chain runtime | benchmark_scaling, plot_chain_runtime, runtime/computation_time.csv | All 42 timing rows meet the caption's 99% target. Minimum 0.9904504. |
| Amplitude damping and dephasing | run_metropolitan_damping, damping/candidates.csv and matched-protocols.csv | Both no-cutoff enumerations complete, 10,935 each. Best 7.300 and 10.060 bits/s respectively. |
| Localized heterogeneity | run_optimistic_fault_controls, heterogeneity/candidates.csv | Healthy 10,935/10,935. Slow link 6,558/10,935 at best 0.850 bits/s. Low fidelity 10,921/10,935 at best 4.800 bits/s. |
| Optimistic policy grid | run_metropolitan_interplay_40km, metropolitan/ | Memory 12,829/18,007. Generation 14,519/16,474 including five errors among the unresolved. Refinement 11,745/11,916. |
| Calibrated ion policy grid | run_trapped_ion_single_photon, ion-calibrated/ | Memory 11,838/17,308. Generation 9,783/12,365. The separate stage trace supplies no plotted results. |
| Postselection | run_ion_stage_a_star with --grid-cutoffs, ion-stage-a-star-grid/ | 219,780/219,780. D then C then B, Φ pairs throughout, 30 ms, 6.196994 × 10⁻⁷/s. All 8,140 unrestricted-outcome controls have zero negativity. |
| Validation | plot_validation, seed 18742 | Retained deterministic mass 0.999998895 at 256 bins. Maximum direct versus FFT coordinate difference 1.2 × 10⁻¹⁴. |

The two policy figures use plot_policy_regimes. The regenerated policy, validation and runtime PDFs matched the manuscript when rendered by Poppler at 1200 pixels on the long side. The protocol trees and Bayesian illustration are authored in TeX. The historical search trajectory, purification comparison, twirl studies, older ion model and postselection pilots are auxiliary. The short-lived-memory case from the fault driver is outside the two published panels.

The fault snapshot combines the original beta-2 per-case candidates.csv files with coverage at both final horizons from their evaluation JSON files. The grid summary and settings come from results/paper/ion-stage-a-star-grid. Full schedules can be regenerated using the root README. The supplementary claim that all swap trees converge by 2¹⁷ needs updating for the full grid. The recorded cap was 2²¹ and the largest accepted horizon was 2²⁰. The damping comparison enumerates trees **without** cutoffs despite the wording in the Results section.

## Retry the actual candidate lists

Run from the repository root in a shell that continues after exit code 2.

```sh
source venv/bin/activate
python -m script.paper.toward-resolution.run_optimistic_fault_controls
python -m script.paper.toward-resolution.run_metropolitan_interplay_40km
python -m script.paper.toward-resolution.run_trapped_ion_single_photon
```

The three independent commands process 4,391, 6,211 and 6,611 distinct baseline retries, respectively. Identical hardware, tree and cutoff combinations share a calculation across panels and refinements. Completed reference rows are retained. Replaying the saved Bayesian proposals preserves the original experiment. It does not certify a global optimum over untested proposals.

Use `--plan` for counts, `--limit 2` for a small batch, `--case low-fidelity-link` for the smaller fault, or `--errors-only` for the five metropolitan FFT errors. Each command uses one process. Run one invocation per study at a time. The first pass caps inputs at 1,048,576 bins, four times the original cap. To continue, repeat with `--max-horizon 2097152`, then larger powers of two if resources permit. Each doubling increases work and memory substantially. A full pass may take days. Some very rare tight-cutoff protocols can require impractically large horizons. A cap alone never establishes convergence.

Each horizon is checkpointed under results/paper/toward-resolution/STUDY/checkpoints. Repeating a command reuses complete records and extends limited records when the cap increases. At the end of a pass, counts.json and merged CSVs include **all** rows even after a limited run. Exit 2 with counts means unresolved rows remain. Exit 0 after a simulation means all rows passed. Inspect status and error fields before reporting results. An unresolved score is unknown. Keep reporting the best converged tree until the entire enumeration passes.

```sh
python -m script.auxiliary.check_convergence results/paper/toward-resolution
python -m script.paper.plot_policy_regimes \
  --metropolitan-sweep results/paper/toward-resolution/metropolitan \
  --ion-sweep results/paper/toward-resolution/ion-calibrated \
  --output-dir results/paper/toward-resolution/figures
```

The checker audits the checkpoints present. Use the counts files for completeness. Compare regenerated strategy-comparisons CSVs and heterogeneity/winners.csv against the paper before replacing any figures or updating the supplementary counts.

## Numerical checks

Use the repository NumericalPolicy at two successive doubled horizons. Require joint probability ≥ 0.999 at each, relative mean change ≤ 0.002, and absolute changes ≤ 0.00002 for both basis errors, fidelity, secret fraction and negativity. Both secret bits per bin and negativity per second must change by at most 10⁻¹² + 0.005 times the new absolute rate. Terminal renewal sums all retries, so the horizon limits inputs to the final operation.

The finite-cutoff copies use the swap-only survival-bin calculation for intermediate swaps and distillation. With positive signalling delay a success involving bin H−1 cannot enter the prefix. Earlier forced aborts still contribute. At a final swap with a bare elementary link, every partner at or beyond H−1 forces an abort if the elementary arrival is at most H−2−C. Count these outcomes and require omitted elementary mass ≤ 10⁻¹⁸. Other final joins retain ordinary joint coverage. The grid copies start at 16,384 bins to avoid small-FFT failures. The fault copy restarts at the old cap. The original drivers and reference CSVs remain available for comparisons.

## Pilot on 15 December 2026

[25 distinct retries](pilot.csv) yielded 20 complete records. All 14 missing low-fidelity trees passed and the winner remained at 4.8003305484 bits/s. Two slow-link trees passed, leaving 4,375 unresolved. Two optimistic refinements and two ion candidates passed. The two policy comparison CSVs were unchanged. All five original FFT errors now reach the cap but remain below coverage. The pilot CSV is a record of the checks, separate from the original references. A fresh checkout recomputes these cases.
