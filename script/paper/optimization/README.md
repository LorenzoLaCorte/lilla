# Hardware grids (Figs. 5 and 6)

Run from the repository root.

```bash
source venv/bin/activate
bash script/paper/optimization/run_sws02.sh --plan
bash script/paper/optimization/run_sws02.sh
```

The run uses seed 42 and 24 single-threaded processes. It makes 1,000 distinct finite-cutoff proposals at each of the 72 settings of the optimistic model and the 64 settings of the trapped-ion model. Set `WORKERS=4` on a smaller machine. Each process works on one setting at a time. Repeat the command to resume. Use a new `--output-dir` if you change `--seed`, `--gp-shots`, `--coverage` or `--max-horizon`. The last two options control the screening stage. `--pilot --gp-shots 32` runs four settings in a separate folder as a quick test.

## Method

At each hardware setting we make 1,000 Bayesian proposals over swap order, distillation placement and a common cutoff, with at most one distillation round per vertex. We also test each proposed tree without a cutoff, and balanced trees on a logarithmic cutoff grid. Proposals are screened at 95% joint input coverage with up to 32,768 bins. The leading candidates are then evaluated again with up to 262,144 bins. A candidate counts only if two consecutive horizons reach 99.9% coverage and agree within the tolerances below. We report the best rate among those.

## Details

Search. The first proposal is balanced swapping with zero cutoff. Proposals come in batches of 16, each with a random stream derived from the seed and the number of earlier proposals. After 20 usable observations, a Gaussian process with a Matérn kernel (smoothness 2.5, length scale 0.25, standardized targets, diagonal regularization 1e-5) ranks a pool of 1,024 points by mean plus 1.96 standard deviations. A quarter of each batch explores the leading trees and two random points come before the ranked ones.

Pruning. Once a screen is positive, a proposal is skipped if an [analytical upper bound](RATE_BOUNDS.md) on its rate is below 99.9% of a lower bound on the rate of a symmetric protocol at the same setting. Skipped proposals and duplicates are replaced. A proposal that does not reach the coverage within the horizon uses one of the 1,000 proposals and contributes no score. Control and validation evaluations do not count towards the 1,000.

Candidates for validation. These are the three leading screens, the leader of each of the three best distinct trees, the same trees without a cutoff, and all five swap orders. For each of the eight balanced trees with the same distillation decision on every link of a level, we add the tree without a cutoff and its best positive finite cutoff from a grid (zero, powers of two in quarter-octave steps, the search limit and the control cutoffs). If a balanced tree is within 10% of the leading validated rate, we refine its cutoff by testing both neighbours at one eighth of the cutoff and halving the distance down to one bin.

Validation. It starts at 16,384 bins. The mean delivery time must agree within a relative 0.002. Basis errors, fidelity, secret fraction and negativity must agree within 2e-5. Rates must agree within 1e-12 plus 0.005 times the rate. The figures use validated rates. When two protocol classes are within 0.1% of the best rate, the hatching shows the one with fewer mechanisms.

Each run writes to its own folder and needs no earlier results. Exact floating-point values can depend on the numerical libraries and the processor. Each setting records the seed, the dependencies, the simulator fingerprint and the numerical policy.

## Output

A fresh run writes to `results/paper/toward-final/`. Each model has `index.csv` and two sweep tables. Each setting has the acquisition history, the trace, the skipped proposals, the screen records and `validated.csv`. Individual evaluations are in `evaluations/` and `validation/evaluations/`. `figures/` holds the two PDFs and the comparison of protocol classes.

The run used in the paper is saved in `data/paper/optimization/final/` without the individual evaluations.

## Removing distillation or the cutoff (Supplementary Figs. S2 and S3)

```bash
bash script/paper/optimization/run_matched.sh
python -m script.paper.optimization.plot_matched
```

The first command takes the best protocol at each setting from `index.csv` and evaluates it again without its DEJMPS rounds, without its cutoff, and without both. The swap order stays the same and nothing is reoptimized. If the protocol does not use a mechanism, removing it changes nothing, so some variants coincide. The reference setting is shared by the two panels and is evaluated once. The second command draws the two figures from the saved tables.

By default the input is the saved search in `data/paper/optimization/final/` and the output goes to `results/paper/matched/`. To start from a fresh search, add `--source results/paper/toward-final --output results/paper/matched-new`. The source folder is only read. It must contain `screening.json` and both `index.csv` files. If it also contains the validation checkpoints, they are reused. Other evaluations are run with the validation settings. The script uses two workers unless `WORKERS` is set, and fails if an evaluation does not converge.

The `variants` tables list the four protocols per setting with their rates and coverage. The `effects` tables list the four rates side by side: `R00` with swaps only, `R10` with the DEJMPS rounds, `R01` with the cutoff and `R11` for the best protocol. `delta_D = R11 - R01` and `delta_C = R11 - R10` are the losses on removing distillation and the cutoff. `interaction = R11 - R01 - R10 + R00` is positive when the two together gain more than the sum of their separate gains. These numbers describe one protocol per setting. They do not compare the best protocols of each class.

In the figures, a white cell means the best protocol does not use the mechanism and a dotted cell means its rate is below 1e-11. A missing rate is left blank in the tables and drawn grey.
