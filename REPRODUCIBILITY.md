# Reproducing the paper

Each experiment has a folder of scripts in `script/paper/` and a folder of saved results in `data/paper/`. For each one you can

1. rerun the calculation (output goes to `results/paper/`, which Git ignores),
2. redraw the figure or table from the saved results, without simulating anything,
3. check the saved results against the numbers in the paper and against the convergence criteria.

Install the dependencies as described in the [README](README.md) and run all commands from the repository root. The longer scripts accept `--plan`, which prints what would be run and exits. They save checkpoints, so an interrupted run continues when the same command is repeated.

## Check everything

This takes about a minute.

```sh
for e in validation scalability damping heterogeneity optimization postselection; do
  python -m script.paper.$e.verify || break
done
```

Each script prints one line per check and exits with an error if any check fails.

## Redraw the figures

```sh
python -m script.paper.validation.run
python -m script.paper.scalability.plot
python -m script.paper.damping.plot
python -m script.paper.optimization.plot_policy_regimes
python -m script.paper.optimization.plot_matched
python -m script.paper.postselection.direction --from-archive
```

The PDFs are written to `results/paper/figures/`. Add `--output-dir` to write elsewhere. The last command prints Supplementary Table S2. Figures 1, 3, 4, 7 and 9 are diagrams drawn in TeX. The protocols they show are in the saved tables.

## Experiments

### Validation (Fig. 8)

```sh
python -m script.paper.validation.run       # rerun and draw
python -m script.paper.validation.verify
```

The script compares the evaluator with 250,000 Monte Carlo trials on density matrices (seed 18742). It runs in a few seconds, so no results are saved.

### Scalability (Fig. 2)

```sh
python -m script.paper.scalability.run --max-horizon 16777216
python -m script.paper.scalability.plot
python -m script.paper.scalability.verify
```

`data/paper/scalability/computation_time.csv` has the three timings per case and `computation_time.json` the machine they were taken on. New timings depend on the machine, so `verify` checks the saved ones. To plot new timings, pass the new CSV to the plot script.

### Damping (Fig. 3, Supplementary Table S1, Supplementary Fig. S1)

```sh
python -m script.paper.damping.run --beta 2            # 10,935 trees, with and without amplitude damping
python -m script.paper.damping.t1_sweep                # 429 trees at 23 values of T1
python -m script.paper.damping.t1_sweep --full         # all 10,935 trees at four values of T1
python -m script.paper.damping.twirl --workers 4       # Pauli-twirled memory
python -m script.paper.damping.plot                    # Supplementary Fig. S1
python -m script.paper.damping.verify --recompute
```

Saved results are in `data/paper/damping/`. `enumeration/matched-protocols.csv` holds the rows of Supplementary Table S1 and `enumeration/winners.csv` the two trees of Fig. 3. `t1-sweep/` holds the sweep and `twirl/` the twirled enumeration. With `--recompute`, `verify` also evaluates the two optimal trees again and compares them with the saved values.

### Heterogeneity (Fig. 4)

```sh
python -m script.paper.heterogeneity.run --beta 2
python -m script.paper.heterogeneity.verify
```

`data/paper/heterogeneity/winners.csv` gives the best tree for each chain and `candidates.csv` all 10,935 trees, including those that did not converge. `experiment.json` records the hardware.

### Optimization (Figs. 5 and 6, Supplementary Figs. S2 and S3)

```sh
WORKERS=24 bash script/paper/optimization/run_sws02.sh     # the search, about a day on 24 cores
bash script/paper/optimization/run_matched.sh              # remove distillation or the cutoff from each best protocol
python -m script.paper.optimization.plot_policy_regimes    # Figs. 5 and 6
python -m script.paper.optimization.plot_matched           # Supplementary Figs. S2 and S3
python -m script.paper.optimization.verify
```

`data/paper/optimization/final/` holds the search used in the paper, with 1,000 proposals per hardware setting. For each model, `index.csv` lists the best protocol per setting, `sweep.csv` and `memory/sweep.csv` hold the data of the two panels, and `settings/<setting>/validated.csv` lists every validated evaluation with its coverage at both horizons. `matched/` holds the data of Supplementary Figs. S2 and S3. The [experiment README](script/paper/optimization/README.md) describes the search in detail.

`data/paper/optimization/search-300/` is an earlier search with 300 proposals per setting. The paper does not report it. It is kept because the postselection experiment tests the cutoffs that this search proposed, and because some tests read it.

### Postselection (Fig. 7, Supplementary Table S2)

```sh
python -m script.paper.postselection.run --grid-cutoffs --workers 6 --max-horizon 2097152
python -m script.paper.postselection.direction             # Supplementary Table S2
python -m script.paper.postselection.verify
```

`data/paper/postselection/schedules.csv.gz` holds all 219,780 evaluations and `summary.json` the best protocol. `direction.csv` holds Supplementary Table S2. `verify` recomputes that table, which takes a few seconds.

## What is not saved

The checkpoints of the individual evaluations (about 2 GB) are not in the repository. The commands above recreate them.
