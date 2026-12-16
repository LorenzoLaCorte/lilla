# Exploratory Bayesian searches

Use these scripts to find promising protocols for a later accuracy check. The two studies share a pool of 24 single-threaded workers on an idle sws02. Run from the repository root with the Lilla dependencies installed. Keep the sibling `toward-resolution` package available because the studies reuse its finite-cutoff evaluator.

```bash
source venv/bin/activate
bash script/paper/toward-better-optimization/run_sws02.sh --plan
bash script/paper/toward-better-optimization/run_sws02.sh
```

The default plan makes 1,000 distinct finite-cutoff proposals **per hardware setting**. The optimistic metropolitan grid has 72 settings and maximizes BBM92 bits/s. The calibrated ion grid has 64 and maximizes negativity/s. The 1× reference belongs to both panels and runs once. The driver schedules the slower settings first. For a single grid append `--study metropolitan` or `--study ion-calibrated`. Set `WORKERS=12` before the launcher to reduce concurrency.

## What changes from the paper

- The four-link models, source calibration, seed 42, β = 1, tree decoder, logarithmic cutoff coordinates and score definitions follow the original searches. The first probe uses balanced swaps at zero cutoff. Each proposed tree also gets an unrestricted-waiting comparison. Cached baseline evaluations and the original fixed control schedules are outside the proposal count. The separate metropolitan cutoff refinement, fault enumeration and Bell postselection studies are outside this run.
- The search accepts the first horizon with at least **95% joint input coverage** and finite metrics. It starts at the next power of two at or above eight mean elementary waits, with a floor of 256 bins, and doubles up to 32,768 bins. These screening rules supersede the inherited evaluator's initial horizon and stability tolerances. To change them use e.g. `--coverage 0.98 --max-horizon 65536 --output-dir results/paper/alternate-screen`. The terminal renewal and survival-bin handling remain in use.
- Unresolved finite proposals consume budget. They supply no GP observation. A screened zero is an observation. Rates from this run may be biased by truncation. Recheck the best trees, close alternatives and matched baselines with the paper's two-horizon stability criteria before using them in publication.
- For speed, fit one GP per batch of 16 distinct proposals after at least 20 usable finite scores. Use the five normalized paper coordinates, a fixed Matérn-5/2 kernel with length scale 0.25, normalized targets and diagonal regularization of 0.00001. Rank a 1,024-point pool by predicted mean plus 1.96 standard deviations. A quarter of the pool explores new cutoffs on leading trees. Two random probes per model-guided batch retain exploration. Identical decoded tree/cutoff pairs are skipped. This is a fresh search with a different fitting schedule. Compare the first 300 shots to 1,000 **within the new run** to isolate the effect of more proposals.

## Dynamic certified pruning

Each setting starts with its fixed controls. After every positive finite screen, the search computes an independent [analytic rate lower bound](../toward-resolution/RATE_BOUNDS.md) for eligible symmetric protocols. It keeps the strongest bound L and skips a new finite proposal only if its rate ceiling is strictly below 0.999 L. The 95% screening score never supplies L. The comparison covers the overall optimum including controls. A skipped proposal may still be relevant within a restricted policy class.

A skipped candidate consumes no shot and supplies no GP observation. The search continues down the acquisition ranking until the batch fills. Every retained shot gets a matched unrestricted comparison. Fixed controls always run, and a proposed control can reuse its cached evaluation. A horizon-limited shot still counts. The first 300 and full-budget scores describe a control-informed search even though the scores exclude separately added controls.

## Outputs and resumption

Results go under `results/paper/toward-better-optimization/{metropolitan,ion-calibrated}/`. The grid index is refreshed as settings finish. Each setting has a directory with the following files.

| File | Use |
| --- | --- |
| `exclusions.csv` | Skipped proposals in order, replacement shot number, coordinates, rate ceiling, comparator and certified lower bound |
| `trace.csv` | Proposal order, coordinates, protocol, cutoff, score, matched unrestricted score, running finite best and statuses |
| `candidates.csv` | All unique evaluations, including controls, coverage, horizon, metrics and elapsed simulation time |
| `shortlist.csv` | Ten highest screening scores across proposals, baselines and controls for later verification |
| `gp_history.json`, `evaluations/` | Resumable batch history and individual evaluations including attempted horizons |

The index fields `best_through_300` and `best_through_budget` include matched unrestricted baselines and exclude separately added controls. The overall `best_score` includes controls. Completion means the proposal budget was used. Check `finite_observations` for the count with usable finite scores.

The grid index counts skipped proposals in `excluded`. The history stores their certificates alongside the next retained shot. The driver rejects older screening settings to protect the previous trajectories. For an existing pre-pruning output directory, pass a fresh path such as `--output-dir results/paper/dynamic-search` and use that same path on resume. For a custom pilot path, also pass `--pilot-dir results/paper/dynamic-search/pilot` to the estimator.

Repeat the command after interruption. Each unique evaluation is checkpointed and proposal history is saved after each batch. Increasing `--gp-shots` continues the sequence, even from a partially filled batch. Use a new directory for different numerical settings. Run a single launcher per output directory.

## Pilot and runtime estimate

```bash
WORKERS=4 bash script/paper/toward-better-optimization/run_sws02.sh --pilot
python -m script.paper.toward-better-optimization.estimate
```

The isolated pilot covers both grids at fidelity coordinate 0.91 (ion excitation 0.09), at reference speed and maximum speed. The estimate combines the actual attempted horizons with previous sws02 timing samples under 24-worker load, interpolates intermediate speeds and simulates scheduling. It assumes the same hardware is available exclusively. Different search trajectories, memory lifetimes, filesystem latency and CPU contention can change the result. Use `--pilot --gp-shots 64` for a quick functional check only.

### December 2026 pilot before dynamic pruning

The four 1,000-proposal local runs produced 304 screened metropolitan and 183 screened ion finite scores at reference speed. At the fastest settings they produced 986 and 974, respectively. None of these four settings showed a material best-score improvement after proposal 300. These are screening observations for one source coordinate, so they cannot establish saturation across both grids.

The idle-machine estimate is 22.3 metropolitan and 31.9 ion worker-hours, or about 2.5 hours of elapsed time with the shared 24-worker pool. Budget 2–4 hours for planning. This is an extrapolation from the four pilot histories and sws02 timings for the earlier resolution workload. It excludes staging, environment setup and strict follow-up evaluations.
