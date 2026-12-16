# Comparing the 1,000-shot searches with the manuscript

16 December 2026. Run from the Lilla root after copying the sws02 snapshot.

```bash
source venv/bin/activate
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m script.paper.toward-final.compare --workers 5
```

The default snapshot is `results/paper/sws02-20261215`. Its `toward-final/comparison.csv` contains one row per setting, with both candidate pools and the result of keeping their best converged score. `checks.csv` records each validation, including the extra horizon for each search winner. The per-setting evaluations are resumable. The inputs are the original resolution export and the full Bayesian search. Both grids share the 1× setting across panels. The baseline matches all 136 plotted rates and policy labels in the snapshot.

## Search and validation

The exploratory search used 95% coverage at one horizon up to 32,768 bins. It screened 56,119 of 72,000 finite proposals in the optimistic grid and 35,800 of 64,000 in the ion grid. The other 44,081 proposals reached the horizon limit. The search replaced another 133,193 proposals excluded by analytical bounds. Exclusions concern the overall objective including controls. A class-specific comparison requires its own witnesses.

At each setting we validated the three highest screening scores, the highest score for each of the three leading distinct trees, and the leaders through shots 300 and 1,000 including matched unrestricted runs. We added the unrestricted counterpart of every selected tree and removed duplicates. Every selected candidate passed 99% coverage plus the manuscript stability tests at two successive horizons. Of 1,063 checks, 1,060 also reached 99.9% at both horizons. The best rechecked candidate per setting passed a further doubling in all 136 cases. The largest relative change for a positive winning rate was below 1.8e-7. Selection favours candidates that were already cheap enough to screen. These checks establish stability for the shortlist. The other proposals and the paper's 6,847 unresolved cases retain their previous evidence status.

| Comparison across settings | Optimistic | Ion |
| --- | ---: | ---: |
| Settings | 72 | 64 |
| Screen improved from shot 300 to 1,000 by over 1% | 3 | 14 |
| Screen beat manuscript by over 0.1% | 50 | 41 |
| Validated shortlist beat manuscript by over 0.1% | 0 | 20 |
| Within 0.1% of manuscript, including equal zeros | 71 | 40 |
| Manuscript beat validated shortlist by over 0.1% | 1 | 4 |
| Rechecked leader beat the rechecked first-ranked screen by over 0.1% | 45 | 7 |
| Display class changed after pooling | 0 | 3 |

The 0.1% window follows the figures. It is a display convention, not an uncertainty interval. The 300-to-1,000 comparison follows one trajectory and omits standalone controls. The manuscript used different acquisition and refinement procedures. A single seed cannot isolate the causal effect of budget. Ten of the 20 better ion candidates first appeared after shot 300. The selected candidates available by shot 300 already improve 14 ion settings, with some improved again later.

## Implications

* Preserve unrestricted waiting. In the optimistic grid, restricting validation to the leading screens, diverse trees and budget leaders left 40 settings more than 0.1% below the paper. Adding their matched unrestricted alternatives reduced that count to one. For the same 1,614 positive finite objectives available in both the paper and the screens, 157 screening scores exceeded the converged rate by over 1% and none fell below it by over 1%. Truncating long waits can depress estimated mean time and inflate rates. The paper's optimistic refinements remain competitive.
* In the ion grid at excitation 0.13 and 64× memory, a 995-bin cutoff improves the best rate from 0.006653 to 0.007552 per second. This changes the displayed intervention from distillation alone to distillation with a cutoff. At 16× generation and reference memory, the same excitation gives a 9.97-fold gain with a nine-bin cutoff. At excitation 0.07 and 64× generation, the gain from 0.9053 to 1.1196 per second is substantial in absolute units.
* At reference hardware, the excitation 0.09 winner reverses the previous sequential swapping direction while keeping the two-bin cutoff. The mean stays around 6.86 hours and the rate rises 17.6%. At 0.11 the new tree retains the five-bin cutoff and reduces the estimated mean from roughly 15 million years to 53,000 years. At 0.13 the new positive rate of 6.01e-21 per second corresponds to about 17 billion years per delivery. The other new positive cell is excitation 0.15 at 4× memory. Both new cells use distillation and a cutoff. For such rare successes, horizon stability alone cannot rule out systematic floating-point error. Check success probabilities with independent arithmetic before relying on the precise rates.
* Retain old winners. At excitation 0.15 and 64× generation the manuscript achieves 0.02287 per second against 0.0009744 on the new shortlist. Pool validated candidates and keep the search origin with each result.

## Next experiment

Start from the union of validated trees, unrestricted controls and paper refinements. Reuse exact hardware, tree and cutoff matches. Search integer neighbours of strong cutoffs and transfer successful trees across adjacent hardware settings, especially on the ion grid. Reserve additional seeds for settings with late improvements or conflicting winners. Include the runner-up from each intervention class when testing class-specific claims. Rerank competitive candidates with two horizons and double once more for close calls. Retain the analytical exclusions separately from convergence. Check whether remaining unresolved candidates could beat the pooled incumbent before making optimality claims. The current script performs the pooled comparison and validation stage only.
