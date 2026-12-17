# Reproduce the two policy grids

From the repository root, use the pinned Python environment described in the root README.

```bash
source venv/bin/activate
bash script/paper/toward-final/run_sws02.sh --plan
bash script/paper/toward-final/run_sws02.sh
```

The default run uses seed 42, 24 single-threaded processes and 1,000 distinct finite-cutoff proposals at each of 72 metropolitan and 64 ion settings. Set `WORKERS=4` before the launcher on a smaller machine. Each process owns one setting at a time. Repeat the command to resume. Use a fresh `--output-dir` when changing `--seed`, `--gp-shots`, `--coverage` or `--max-horizon`. The last two options control screening. Use `--pilot --gp-shots 32` for a four-setting smoke test in a separate pilot directory. Run tests with `python -m pytest -q src/tests/test_paper_final*.py`.

## Methods

At each hardware setting we made 1,000 Bayesian proposals over swap order, distillation placement and a common waiting cutoff, with at most one distillation round per vertex. We also tested unrestricted waiting and balanced trees on a logarithmic cutoff grid. We screened proposals at 95% joint input coverage up to 32,768 bins and ranked finalists only after two consecutive horizons reached 99.9% coverage and passed the stability tests, up to 262,144 bins. We report the best converged rate found.

## Implementation details

* The five coordinates use the manuscript decoder. The first probe is balanced swapping at zero cutoff. Each batch of 16 uses a random stream derived from the seed and the preceding proposal count. After 20 usable observations the Gaussian process uses a fixed Matérn kernel with smoothness 2.5 and length scale 0.25, standardized targets and diagonal regularization 0.00001. Rank a pool of 1,024 points by mean plus 1.96 standard deviations. One quarter explore leading trees. Two random probes precede the ranked points.
* A positive screen can nominate a symmetric comparator. A [global analytical bound](RATE_BOUNDS.md) skips a proposal only if its ceiling is strictly below 99.9% of the comparator lower bound. Replace excluded proposals and duplicates. A horizon-limited proposal consumes a shot and contributes no score. Control and validation evaluations are outside the proposal count.
* Select the three leading screens and the leader of each of the three highest-ranked distinct trees. Include unrestricted waiting for those trees and all five swap orders. For all eight balanced trees with uniform distillation decisions per level, include unrestricted waiting and the best positive finite screen over zero, rounded powers of two spaced by a quarter octave, the finite search limit and the study control cutoffs. Refine the best positive finite cutoff per balanced tree within 10% of the leading validated rate by testing both neighbours at a distance of one eighth of the cutoff, rounded to at least one bin, then halving the integer distance to zero.
* Validation starts at 16,384 bins. The relative mean-time tolerance is 0.002. The absolute tolerance for basis errors, fidelity, secret fraction and negativity is 0.00002. Rates must agree within 1e-12 plus 0.005 times the current magnitude. The plots use validated scores and favour fewer interventions within 0.1% of the maximum. Unresolved candidates can still affect rankings.
* Each invocation uses its own output tree and requires no previous paper results. Exact floating-point trajectories can depend on the numerical libraries and processor. Settings record the seed, dependencies, simulator fingerprint and numerical policy.

## Outputs

Under `results/paper/toward-final/`, each study has an index and two sweep tables. Each setting has the acquisition history, trace, exclusions, screen records and `validated.csv` with both endpoint coverages. Full attempts are in `evaluations/` and `validation/evaluations/`. The figures directory contains the two policy PDFs and their strategy tables, plus the reference ion rates and delivery times. The reference plot shows the current run alone. The previous two-search comparison can be reproduced from Git revision 9bf9c83 and its archived snapshot.

### Matched mechanism figures

From the repository root, run

```bash
source venv/bin/activate
bash script/paper/toward-final/run_matched.sh
```

The default input is `results/paper/sws02-20261216/toward-final/`. To use a fresh
complete two-study run, append `--source results/paper/toward-final --output results/paper/matched-new`.
The launcher defaults to two workers. Set `WORKERS` to change this.
The source directory is read-only for this analysis. It needs screening.json
and both index.csv files. Matching validation JSON checkpoints save computation.
Missing evaluations run directly at the final validation settings with no
screening or pruning. Rerunning reuses the new checkpoints.

Each grid setting uses the exact highest-rate protocol in index.csv. The main
figure may prefer a simpler hatch within 0.1% of that rate. We keep the swap
order and remove DEJMPS operations, the global cutoff, or both. An absent
mechanism stays absent, so some variants coincide. No rates are reoptimized.
The reference setting is evaluated once and appears on both axes.

Under `results/paper/matched/`, the variants CSVs contain protocols, task IDs,
coverage at both horizons and rates. The effects CSVs contain the paired rates
and differences in bits/s or negativity/s. R00 keeps only swaps, R10 retains
any DEJMPS, R01 retains any cutoff and R11 is the selected protocol.
The two contributions measure the loss on removing each mechanism separately.
They overlap by the interaction R11 − R01 − R10 + R00. The interaction is
descriptive for this protocol. It cannot establish a class-wide optimum.
Each figure shows the share of the selected rate lost on removing DEJMPS or the
cutoff. White cells mark an absent mechanism and dotted cells a selected rate
below 1e-11. Missing rates remain blank in the CSVs and appear grey in the PDFs.
The launcher exits
unsuccessfully if an evaluation is unresolved. Small differences may reflect
numerical tolerances.

Regenerate the two PDFs in `figures/` from the effects CSVs alone with

```bash
python -m script.paper.toward-final.plot_matched
```
