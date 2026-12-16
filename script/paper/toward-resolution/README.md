# Main-text evidence and convergence

See the [experiment plan and supplementary outputs](EXPERIMENT_PLAN.md) for the cluster run and per-setting optimization histories.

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

From the repository root with a local virtual environment on sws02, use the launcher for the first pass.

```sh
source venv/bin/activate
bash script/paper/toward-resolution/run_sws02.sh --plan
bash script/paper/toward-resolution/run_sws02.sh
```

The launcher runs 6 fault, 8 metropolitan and 10 ion processes concurrently at reduced priority. Each worker uses one numerical thread. It waits for all three studies. The 24 workers share 16 physical cores. The earlier 12-worker benchmark measured a peak below 1 GiB per worker at the first cap. Check other users’ load and memory before extending horizons. The launcher does not stage files or install dependencies.

Use `bash script/paper/toward-resolution/run_sws02.sh --check` after a run to rebuild exports from the reference inputs and checkpoints without new simulations. Run this on the same checkout and environment after the workers have stopped. A plan only checks inputs and prints the work list. A successful plan provides no convergence evidence.

For separate runs, launch these commands individually and append the desired worker count with `--workers N`.

```sh
source venv/bin/activate
python -m script.paper.toward-resolution.run_optimistic_fault_controls
python -m script.paper.toward-resolution.run_metropolitan_interplay_40km
python -m script.paper.toward-resolution.run_trapped_ion_single_photon
```

The three independent commands process 4,391, 6,211 and 6,611 distinct baseline retries, respectively. Identical hardware, tree and cutoff combinations share a calculation across panels and refinements. Completed reference rows are retained. Replaying the saved Bayesian proposals preserves the original experiment. It does not certify a global optimum over untested proposals.

Use `--plan` for counts, `--limit 2` for a small batch, `--case low-fidelity-link` for the smaller fault, or `--errors-only` for the five metropolitan FFT errors. Each individual driver defaults to one worker. Run one invocation per study at a time. The first pass caps inputs at 1,048,576 bins, four times the original cap. To continue, repeat with `--max-horizon 2097152`, then larger powers of two if resources permit. Each doubling increases work and memory substantially. A full pass may take days. Some very rare tight-cutoff protocols can require impractically large horizons. A cap alone never establishes convergence.

The default 99% runs use `results/paper/toward-resolution/coverage-99/STUDY/checkpoints`. For the original 99.9% policy, set `COVERAGE=0.999` before the launcher command or use `--coverage 0.999` on an individual driver. This reuses the original `results/paper/toward-resolution/STUDY` directories. The stricter completed reference rows qualify under either policy. The worker pool reports an estimated remaining duration every 25 newly evaluated candidates and at completion. Estimates reflect observed throughput and may increase as slower cases run.
 Repeating a command reuses complete records and extends limited records when the cap increases. At the end of a pass, counts.json and merged CSVs include **all** rows even after a limited run. Exit 2 with counts means unresolved rows remain. Exit 0 after a simulation means every row is either numerically complete or excluded from the overall maximum by a [rate certificate](RATE_BOUNDS.md). Report the two counts separately. Inspect status and error fields before reporting results. An unresolved score is unknown. Keep reporting the best converged tree until the entire enumeration passes.

```sh
python -m script.auxiliary.check_convergence results/paper/toward-resolution/coverage-99
python -m script.paper.plot_policy_regimes \
  --metropolitan-sweep results/paper/toward-resolution/coverage-99/metropolitan \
  --ion-sweep results/paper/toward-resolution/coverage-99/ion-calibrated \
  --output-dir results/paper/toward-resolution/coverage-99/figures
```

The six input CSVs are pinned by SHA-256 after matching all accepted rows to their two final checkpoint horizons and scores. The metropolitan refinement used both the original and audit-resume checkpoints. A changed input requires a fresh audit. The replay validates candidate identity, the two consecutive horizons and stability before accepting any new score. The parent alone writes merged results. The auxiliary checker audits the checkpoints present. Use the counts files for completeness. Compare regenerated strategy-comparisons CSVs and heterogeneity/winners.csv against the paper before replacing any figures or updating the supplementary counts.

## Numerical checks

Use the repository NumericalPolicy at two successive doubled horizons. Require joint input probability ≥ 0.99 at each (0.999 in strict mode), relative mean change ≤ 0.002, and absolute changes ≤ 0.00002 for both basis errors, fidelity, secret fraction and negativity. Both secret bits per bin and negativity per second must change by at most 10⁻¹² + 0.005 times the new absolute rate. Terminal renewal sums all retries, so the horizon limits inputs to the final operation.

The finite-cutoff copies use the swap-only survival-bin calculation for intermediate swaps and distillation. With positive signalling delay a success involving bin H−1 cannot enter the prefix. Earlier forced aborts still contribute. At a final swap with a bare elementary link, every partner at or beyond H−1 forces an abort if the elementary arrival is at most H−2−C. Count these outcomes and require omitted elementary mass ≤ 10⁻¹⁸. Other final joins retain ordinary joint coverage. The grid copies start at 16,384 bins to avoid small-FFT failures. The fault copy restarts at the old cap. The original drivers and reference CSVs remain available for comparisons.

## Interpreting 99% and the horizon cap

Li et al. (TQE, appendix.tex line 32) use a heuristic 99% cumulative delivery probability. The QCNC manuscript (main.tex line 478) describes 99% coverage of the end-to-end distributions. Lilla sums the final renewal analytically. Its 99% criterion applies to the represented input pair probability at the final operation, including the known aborts described above. Report that quantity explicitly. The original Lilla supplementary draft describes 99.9%. A change to 99% must be disclosed with updated counts and sensitivity checks on reported winners.

At the old horizon of 262,144 bins, 193 fault, 152 metropolitan and 144 ion retries had last-horizon coverage in [0.99, 0.999). This says nothing about passing the preceding horizon or the metric tolerances.

### Why a larger array cannot resolve every candidate

Consider a uniform finite cutoff C and a final distillation. Expand one of its two identical independent input trees, duplicating each distilled subtree. Write n for the number of elementary generation streams in this expansion and p for their common per-bin success probability. At a fixed completion bin, subtract the known signalling delay. The later child must finish at that time, with at most 2C+1 ordered choices for the two child times, including a tie. Recursing over n−1 internal joins gives at most (2C+1)^(n−1) assignments of leaf times.

One can pre-sample independent Bernoulli heralds for each leaf stream and absolute bin, ignoring draws during idle periods. A specific assignment requires n heralds and has probability at most p^n. Earlier failures and restart histories cannot remove that requirement. A union bound over assignments and H bins gives a single-input arrival probability at most H × p^n × (2C+1)^(n−1). The two copies are independent. To pass joint coverage q at H/2, the final H must therefore be at least 2√q / (p^n × (2C+1)^(n−1)). This necessary condition does not guarantee stability. It is used only for finite-cutoff final distillation in the homogeneous policy sweeps.

For example, `d2 d3 s2 d1 d3 s1 d0 d3 s0 d3` at C=1 has n=22 before the last distillation. At q=0.99 this gives lower bounds of 4.93 × 10^46 bins for p=0.0027274926 and 2.13 × 10^38 for p=0.006545. The plan reports how many such bounds exceed the cap. Only a separate rate certificate permits exclusion. Unresolved evaluations still prevent success. The first-pass cap is a resource budget. No feasible common cap can certify all candidates with this dense-array algorithm.

## Pilot on 15 December 2026 (99.9%)

[25 distinct retries](pilot.csv) yielded 20 complete records. All 14 missing low-fidelity trees passed and the winner remained at 4.8003305484 bits/s. Two slow-link trees passed, leaving 4,375 unresolved. Two optimistic refinements and two ion candidates passed. The two policy comparison CSVs were unchanged. All five original FFT errors now reach the cap but remain below coverage. The pilot CSV is a record of the checks, separate from the original references. A fresh checkout recomputes these cases.
