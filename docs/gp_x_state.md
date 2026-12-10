# Joint real-X protocol and cutoff optimization

Run commands from the repository root after `source venv/bin/activate`.
All evaluations are sequential and include classical communication. The physical
backend is `RealXState`, with `bell_outcomes="all_corrected"`,
`distillation_strategy="dejmps"`, `cut_type="memory_time"`, and ideal additional
distillation hardware success. Elementary sources are Werner states specified
by their **Phi+ fidelity F0**, rather than their Werner visibility:
`lambdas = [F0, (1-F0)/3, (1-F0)/3, (1-F0)/3]`.

## Small checks

```bash
source venv/bin/activate
python -m src.scripts.gp_x_state --smoke
```

This runs five five-node cases: isotropic Pauli, anisotropic Pauli, homogeneous
Pauli+AD, and Pauli+AD with node 2 having four times the Pauli or AD rate.
The two Pauli-only controls have the same sum of local mode-decay rates.
Each case makes four BO proposals and evaluates their no-cutoff counterparts:
at most **40 distinct protocol/cutoff evaluations** for the whole smoke run.
The finite cutoffs are 8, 32, and 128. Sources have F0=0.964, p_gen=0.3, and
p_swap=0.9. These faster-generation settings test the pipeline; they are not
the original QCNC hardware scenario.

Results are in `results/x_state_gp/smoke/`, with a `summary.json` per case and
an aggregate summary. Repeat the command to resume without repeating converged
evaluations. To add proposals while preserving the initial-design settings:

```bash
python -m src.scripts.gp_x_state --smoke --gp-shots 8
```

For an even smaller chunk, add `--max-evaluations 6`. That limit applies to new
or resumed protocol/cutoff tasks across the invocation; cache hits are free.
One task can require several horizon doublings. An interrupted finite/baseline
pair resumes at the same proposal.

## Five-node Bayesian versus exhaustive validation

```bash
python -m src.scripts.gp_x_state --preset validation
```

This first makes 24 BO proposals, then enumerates **all 640 five-node protocols
with beta=1** (one distillation per tree vertex at most). Each protocol is
evaluated at C=16, C=64, and no cutoff: **1,920 physical candidates** in total.
Both searches use the same evaluator, source/noise settings, cutoff grid, and
convergence policy, and share cached observations. Validation uses p_gen=0.5,
p_swap=0.95, F0=0.964, Pauli-mode rates (0.001, 0.0014, 0.0008) per node, and
AD rate 0.002 per node. It validates a tractable joint search, without claiming
to reproduce QCNC's numerical rates under different operations and noise.

`comparison.reference_complete` reports whether every enumerated candidate
converged. `gp_to_bf_ratio` and `absolute_gap` compare the best converged
candidates, including the explicitly evaluated no-cutoff policies. A partial
reference is identified as such and has no reported ratio or gap. BO is heuristic: matching the exhaustive
optimum is measured, not assumed. Enumeration is exhaustive only over the
configured integer cutoff grid, not over every possible cutoff.

## Original five-node scenarios and new noise cases

Inspect the plan before starting a paper-hardware run:

```bash
python -m src.scripts.gp_x_state --preset five-node --dry-run
```

Only five-node cases are enabled. The 50 registered cases are:

| Group | Cases |
| --- | --- |
| `qcnc` | Scenario C: beta=1 BO versus brute force; beta=2 BO |
| `fidelity` | F0=0.94, 0.955, 0.97, 0.985, each with beta=0 enumeration and beta=3 BO |
| `noise-grid` | The 4x4 depolarizing/dephasing sweep noted in gp_bell.py, each with beta=0 enumeration and beta=3 BO |
| `large-noise` | The three high-depolarizing/dephasing cases from gp_bell.py, beta=2 BO |
| `noise` | The five Pauli/AD scenarios from the smoke test, using scenario C's p_gen=0.00092 and p_swap=0.85 |

The source parameters of gp_bell's five-node entries are retained as fidelities.
For the legacy whole-link depolarizing/dephasing rates `(d,z)`, equal endpoint
memories use Pauli-mode rates `((d+z)/2, (d+z)/2, d/2)`. This preserves the
whole-link Pauli-only correlation decay. AD rates are per memory node.
The new noise cases use an isotropic rate scale 1/1,400,000, anisotropic
relative rates (0.8,1.3,0.9), and homogeneous AD rate twice the scale.

Use `--group` (repeatable) or shell-style `--case` patterns to select a subset.
For example, test a bounded chunk of the original five-node C comparison:

```bash
python -m src.scripts.gp_x_state --preset five-node \
  --case qcnc_C_beta1_compare --max-evaluations 6
```

This retains the original p_gen=0.00092 and F0=0.964, so it is more expensive
than smoke. It is a pipeline check, not a converged optimization with six tasks.
No cluster workers, parallel objective evaluations, QCNC-conclusion analysis,
or approximation-transfer experiments are included.

## Metropolitan hardware and cutoff comparison

The metropolitan preset has 24 five-node cases. It combines 5, 10, and 20 km
elementary spans with both source fidelities (0.970 and 0.990) and four memory
layouts (uniform reference, uniformly halved or doubled lifetimes, and only the
middle repeater with halved lifetimes). It uses the modeled rows of the hardware
tables. The deployed Zhu et al. row serves as the experimental comparison.

The loss law is \(0.26d+0.20\) dB, with \(d\) in km, applied once to the combined
midpoint photon paths. The existing metropolitan reference note supplies the
zero-loss generation probability of 0.00519713 and \(p_\mathrm{swap}=0.85\).
An attempt slot includes midpoint heralding and 10 µs local overhead, giving
35/60/110 µs at 5/10/20 km. The backend uses its existing whole-slot
communication convention after link generation: one slot per elementary span.
The reference node lifetimes are \(T_1=2.4\) s and \(T_2=1.71\) s. The amplitude
damping rate is \(1/T_1\), and the pure-dephasing rate is
\(1/T_2-1/(2T_1)\). Rates passed to the simulator are per slot.

Run the matched enumeration and both BO searches in sequence:

'''bash
source venv/bin/activate
python -m src.scripts.gp_x_state --preset metropolitan --optimizer bf
python -m src.scripts.gp_x_state --preset metropolitan --optimizer both --gp-cutoff-search grid
python -m src.scripts.gp_x_state --preset metropolitan --optimizer gp --gp-cutoff-search free
'''

Brute force is the metropolitan default. Grid BO reuses the first command's
checkpoint directory and reports a comparison against the exhaustive grid,
which includes no cutoff. Free BO uses a separate directory, probes \(C=0\)
first, then searches positive integer cutoffs up to the grid's upper bound.
It also evaluates the no-cutoff counterpart of every proposed protocol.
The free-search result can be compared with the grid benchmark as a rate
comparison. An optimum over the free interval would require a separate
exhaustive search over that interval.

Use the same case selector, distillation bound, grid, seed, and initial-design
settings in all three commands. For a smaller pilot, append
`--case metro_5km_f97_uniform --max-dists 0 --cutoff-grid-points 3`
to each command. With the defaults, there are 640 protocols per case and
nine finite cutoffs plus no cutoff (6,400 candidates per case). A dry run
prints the cutoff grid and candidate count before simulation.
Plans record the physical hardware values and attempt slot. Metropolitan
summaries show the best rates in bits/s alongside the underlying bits/slot.

## Search and numerical contract

The four protocol coordinates are total distillation count, swapping-tree
coordinate gamma, distillation center eta, and spacing tau. The fifth
coordinate controls the cutoff. `--gp-cutoff-search grid` (the default)
uses a logarithmic grid of rounded integer cutoffs. The default five-node
grid runs from roughly 0.5/p_gen to 32/p_gen with nine points. Set
`--cutoff-min 0` to add zero to the grid and probe it first in BO.

```bash
python -m src.scripts.gp_x_state --smoke --gp-cutoff-search free
```

In `free` mode the first proposal evaluates C=0 on the most balanced swap
tree with zero distillation rounds. This counts toward `--gp-shots`. Subsequent
proposals use a continuous log(1+C) coordinate, rounded and clipped to the
specified positive integer bounds. The default five-node range runs from 1
to roughly 32/p_gen. `--cutoff-min` and `--cutoff-max` set the bounds. The
smoke and validation presets use their own faster test bounds. Evaluations
are cached by decoded protocol and integer cutoff. C=0 requires matching
readiness times and can hit the horizon cap. An unresolved seed leaves the
GP without that observation and the search proceeds.

Each decoded protocol also receives a no-cutoff evaluation, represented by
JSON `null`. Brute force uses the same default finite grid in either mode.
With `free` and `both`,
the result reports both best rates and leaves the optimality gap and ratio
unset because the searches cover different cutoffs. Grid mode provides the
matched comparison. The batch runner uses separate output directories for
the two modes, for example `results/x_state_gp/smoke-free/`.

Decoding uses a local RNG seeded from the run seed and four protocol coordinates.
It does not modify NumPy's global RNG, and changing only the cutoff preserves
the protocol. The original driver's RNG behavior is retained unless callers
explicitly supply the new optional `rng` argument.

The objective is pooled asymptotic BB84 key rate, computed from actual XX/ZZ
errors divided by the finite-horizon mean-time estimate. There is no fitted
tail or fidelity-only surrogate. Horizons double on the original integer grid
until both the previous and current horizon cover at least 99.9% probability,
and successive mean time, errors, fidelity, secret fraction, and key rate
stabilize. Defaults: mean relative tolerance 0.002, quality absolute tolerance
0.00002, key-rate relative tolerance 0.005 plus absolute tolerance 1e-12.
These convergence checks are not rigorous tail-error bounds.

The cutoff accepts `abs(t1-t2) <= C`. Accepted attempts finish at
`max(t1,t2)+t_c`, with storage durations `abs(t1-t2)+t_c` and `t_c`. Cutoff
rejection restarts at `min(t1,t2)+C+t_c`, including abort heralding. Swap
communication uses the longer input length; distillation uses its link length.
Storage is the backend's fixed AD-then-Pauli channel evaluated at each full
duration; no semigroup composition is assumed.

Evaluation statuses are `running`, `complete`, `horizon_limited`, and `error`.
Only `complete` records have an objective key rate; a converged zero is valid.
Unresolved records have `key_rate: null`, retain diagnostics and horizon
estimates, and are omitted from the GP's observations. After an unresolved
proposal, the next proposal uses reproducible random exploration. Rankings
contain only converged candidates, and summaries report missing candidates.

## Checkpoints and resumption

Each case directory contains:

- `settings.json`: canonical physics, decoding/search settings, numerical
  tolerances, dependency versions, and source-code fingerprint.
- `evaluations/<task_id>.json`: atomic checkpoint after every horizon; identity
  includes scenario/numerical fingerprint, full protocol, and cutoff.
- `gp_history.json`: proposals and observations for deterministic ask/tell replay.
- `summary.json`: best finite and no-cutoff results, coverage/completeness counts,
  and exhaustive comparison when requested.
- `run.log` and `invocation.json`: execution diagnostics and resource limits.

Changing the scenario, grid, seed, initial GP design, numerical tolerances, or
evaluation/decoder code requires a new output directory. Increasing `--gp-shots`
extends the saved trajectory. Increasing `--max-horizon` resumes unresolved tails;
the maximum horizon is a resource cap rather than a convergence tolerance.
Recovered observations are appended to history, preserving earlier proposals.
Error records are retried only with `--retry-errors`.

The standalone evaluator also accepts per-node rates, for example:

```bash
python -m src.optimization.gp_asymmetric_x_state \
  --nodes 5 --max-dists 1 --fidelity 0.964 --p-gen 0.3 --p-swap 0.9 \
  --pauli-rates 0.00016 0.00026 0.00018 \
  --ad-rates 0.0004 0.0004 0.0016 0.0004 0.0004 \
  --cutoff-min 8 --cutoff-max 128 --cutoff-grid-points 3 \
  --gp-shots 4 --gp-initial-points 2 --out-dir results/x_state_gp/custom
```

## Later TODO

Refine the cutoff separately for **several leading protocols** after the joint
search, retaining competing tree/placement structures. This is intentionally
deferred; the current search and exhaustive reference use only the shared grid.

Document the communication convention in lilla-overleaf before the real-X
swapping subsection, and update the efficient derivation's zero-communication
assumptions. The external manuscript is not modified by these scripts.

### Trapped-ion reference

Run `python -m src.scripts.gp_trapped_ion` for four 10-km spans. The runner
enumerates 640 schedules on nine finite cutoffs (10 ms to 10 s by default) and
no cutoff, then runs grid and free BO with 500 proposals each, seed 42.
The free search includes a zero-cutoff probe. Progress, restartable checkpoints
and separate summaries are under `results/x_state_gp/trapped-ion-10km/`.
A tied zero key rate does not identify a preferable schedule. Horizon-limited
evaluations are excluded. Increase `--max-horizon` to retry those tails.

The source uses the 2.5% excitation point in Liu et al., Fig. 3
(https://doi.org/10.1038/s41586-026-10177-4): 0.327 heralded pairs/s,
outcome fidelities 0.923 and 0.910. We assume equally likely heralds,
physical correction to Phi+, and isotropic residual Bell errors. The measured
rate already includes optical loss. The default effective 5-ms bin gives
p_gen = 0.001635 and preserves the mean generation time. It is a numerical
discretization, not a measured attempt duration. Classical communication
uses 50 microseconds per span rounded up to a bin per operation. For a
finer discretization, set `--bin-ms` and use a distinct output directory.

The node model approximates the 1.16-s metastable lifetime by amplitude
damping to the qubit ground state. The observed two-ion XX coherence time
of 0.550 s at 17% excitation gives an inferred single-node T2 of 1.10 s
under independent, equal exponential decay. Swapping is deterministic.
We model the 0.95 local Bell-measurement fidelity of Krutyanskiy et al.
(https://doi.org/10.1103/PhysRevLett.130.213601) as a correct Bell label with
probability 0.95 and equiprobable Pauli miscorrections otherwise. Local
distillation gates remain ideal, with the intrinsic DEJMPS acceptance probability.
