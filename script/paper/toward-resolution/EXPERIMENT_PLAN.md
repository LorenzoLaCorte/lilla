# Experiment plan for submission

## What we want to establish

We want to know whether unresolved evaluations change the reported winning trees, rates or conclusions about cutoffs and distillation. We will replay the original candidates, preserve every previously accepted result and compare the revised figures and tables with the manuscript. The Bayesian search budget and proposal order stay fixed.

| Study | Distinct retries | Workers on sws02 | Main comparison |
| --- | ---: | ---: | --- |
| Heterogeneous chains | 4,391 | 6 | Best BBM92 rate and tree for each link fault |
| Metropolitan grid | 6,211 | 8 | BBM92 rate across source fidelity, generation and memory settings, including cutoff refinements |
| Calibrated ion grid | 6,611 | 10 | Negativity per second across excitation, generation and memory settings |

## Production run on sws02

The [rate certificates](RATE_BOUNDS.md) exclude 2,791 metropolitan and 2,241 ion candidates from the overall maximum. The three studies schedule 4,391, 3,420 and 4,370 numerical evaluations respectively. The preflight exports remain in place until each driver writes its final tables. For live status use the log and checkpoint records. The launcher writes its exit code to production.exit via the detached session command.

```bash
ssh sws02
cd ~/lilla-resolution.8FX6PM3M
tail -f production.log
```

The tmux session is `lilla-8FX6PM3M`. After the run, retain production.log, environment.txt, the code and the results tree. Use the check command below only once the session finishes.

## How we will run it

Use the same Lilla checkout, including the archived proposal file and reference CSVs, with the project environment installed on sws02. From the repository root run the following in a persistent shell.

```bash
source venv/bin/activate
bash script/paper/toward-resolution/run_sws02.sh --plan
bash script/paper/toward-resolution/run_sws02.sh
bash script/paper/toward-resolution/run_sws02.sh --check
```

The three studies run concurrently with one numerical thread per worker. The first pass doubles the input horizon up to 1,048,576 bins. Repeat the launch to resume interrupted work. The check command rebuilds exports without new simulations. Exit 2 means unresolved rows remain. Exit 1 indicates a run or export failure. A successful plan only verifies inputs.

Require at least 99% represented joint input mass at both consecutive horizons and the [metric stability checks](README.md#numerical-checks). The final operation sums retries analytically. For a sensitivity comparison, repeat the commands with `COVERAGE=0.999` before `bash`. Keep the original stricter threshold and the proposed threshold explicit in the paper.

**We expect unresolved cases.** At least 5,364 tight-cutoff candidates cannot meet the first cap under the [horizon bound](README.md#why-a-larger-array-cannot-resolve-every-candidate). Report the best converged results and the number unresolved per setting. A blank rate is unknown. A converged zero is a result. Increase the cap selectively where feasible. A bound on required computation does not rule out a competitive rate.

## Supplementary Material

The launcher exports supplementary tables even when some candidates remain unresolved. The default output root is `results/paper/toward-resolution/coverage-99/`. Strict runs use `results/paper/toward-resolution/`. Preserve the complete output directories, including checkpoint JSON, before preparing submission files.

- **Optimization histories.** Under each of `metropolitan/` and `ion-calibrated/`, open `supplement/index.csv` to select a setting. Each linked filename contains all 300 proposals in order, including repeats, the optimizer coordinates and seed, protocol, cutoff, matched unrestricted result, original and updated rates, status, horizon, coverage, mean delivery time and fidelity. The archive covers 72 metropolitan and 64 ion searches. The shared 1× settings appear once.
- **Suggested figure.** Compare the ion runs `F0.85-speed1-memory64.csv` and `F0.85-speed64-memory1.csv` at excitation 0.15. Plot proposal number against the best observed negativity per second. Overlay the retrospectively rescored curve as a separate series. Compare the same trees with unrestricted waiting. Use the explicit alpha column for ion excitation.
- **Suggested tables.** Include original and updated best rates, numbers of distinct candidates, convergence counts and changes in winning protocol class. Use the merged sweep CSVs for distinct evaluations and the proposal files for optimizer behaviour. Repeated proposals count multiple times in a trace. Reference controls and metropolitan refinements outside the search remain in the sweep and matched-cutoff files. Use `heterogeneity/winners.csv` and `heterogeneity/candidates.csv` for the fault comparison.

The column `observed_rate` records what the optimizer learned at that step, with missing observations left blank. The rescored curve uses the same sequence and incorporates recovered evaluations retrospectively. It cannot predict which proposals a fresh optimizer would choose with that feedback. The best finite proposal alone may differ from a plotted winner that includes unrestricted controls or refinement.

The portable [proposal archive](proposals.csv.gz) contains 40,800 ordered proposals matched to both original task IDs through the checkpoint fingerprints. To regenerate only the tables from merged sweeps, run `python -m script.paper.toward-resolution.supplement` or append `--coverage 0.999`. The original GP checkpoints are unnecessary for this step.
