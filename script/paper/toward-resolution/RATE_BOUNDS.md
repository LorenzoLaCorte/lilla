# Rate certificates for the two homogeneous grids

These comparisons apply to the overall best rate among the saved candidates at **one hardware point**. A row marked `excluded` has a rigorous rate ceiling below a positive feasible lower bound for another protocol. Its actual rate is unknown. Keep this status separate from numerical convergence and a zero rate. The argument does not certify the ordering within an intervention class, the ranking of all candidates, or optimality over untested proposals. The heterogeneous study has unrestricted waiting and uses ordinary simulation throughout.

## Candidate upper bound

Expand the **whole** four-span protocol into a binary tree with n independent generation streams, duplicating the input subtree at each distillation. Let p be the elementary heralding probability per bin, C the uniform cutoff in bins and Δ the bin duration in seconds. Imagine immediately restarting the full protocol after each delivery. Use one independent Bernoulli sequence per stream indexed by absolute bin, ignoring unused trials.

A delivery at a specified bin fixes the time of the later child of its final successful join after subtracting the fixed signalling delay. There are at most 2C+1 ordered child-time pairs. Recursion at the n−1 joins allows at most (2C+1)^(n−1) assignments of leaf times. Each requires n specified heralds. All previous retry histories with that assignment still require the same heralds. The probability of delivery at any specified bin is at most

    b = min(1, p^n (2C+1)^(n−1)).

At most one delivery occurs per bin, so the expected number of deliveries through m bins is at most mb. Independent restarts give a renewal process with positive integer interdelivery times T. The elementary renewal theorem gives the limiting expected count per bin as 1/E[T], hence 1/E[T] ≤ b. A protocol that never delivers has zero rate. The BBM92 secret fraction is at most one and two-qubit negativity at most one half. The ceilings per second are therefore b/Δ and b/(2Δ), respectively.

For a fixed tree this ceiling is nondecreasing in C. A certificate at C applies through every tighter cutoff down to zero. No monotonicity of actual delivery times or state quality is required.

## Feasible lower bound

The comparator is a previously converged positive finite-cutoff proposal or control in the same sweep setting. The numerical score only selects eligible protocols. The comparison uses a separate analytic lower bound from [rate_bounds.py](rate_bounds.py). We restrict comparators to trees whose two children have identical structure at every join. The model assumes independent parallel preparation, all corrected swap outcomes, DEJMPS, unit independent hardware success, homogeneous noise, zero longitudinal Pauli rate and equal X and Y decay rates.

**Time.** Start with a mean upper bound M=1/p bins. At each join the two child times are independent and identically distributed. At least half the probability lies in bins 1 through ceil(2M) by Markov's inequality. Partition these bins into B=ceil(2M/(C+1)) consecutive buckets. Cauchy–Schwarz gives probability at least 1/(4B) that both children fall in the same bucket, which guarantees cutoff acceptance. The expected attempt duration is at most 2M plus the join delay d, including aborts. Divide that bound by the lower bound on success probability to bound the renewed mean. Swap acceptance suffices for swap success. For DEJMPS multiply acceptance by the conditional lower bound (1+y²)/2 below. This argument allows correlation between attempt duration and success.

**Quality.** Track lower bounds x,y,z for XX, −YY, ZZ and an upper bound Y for −YY, uniformly over admitted histories. Both Z marginals have lower bound −a. With storage duration at most t=C+d, damping γ and transverse rate r including γ/2, the endpoint contractions are at least 1−γt and 1−rt. The affine shift is between zero and γt. Thus x and y retain at least the factor (1−rt)² and z is at least (1−γt)²z−2γta. Discard a comparator if these bounds lose positivity. Storage preserves the marginal lower bound.

- A swap squares each lower correlation bound and multiplies by the correction factor (4F_BSM−1)/3. The marginal lower bound is preserved because the corrected right marginal is a product with a nonnegative ZZ correlation and a factor in [0,1]. Y² bounds the new −YY from above.
- For DEJMPS the lower bounds for XX, −YY, ZZ become (x²+z²)/(1+Y²), 2xz/(1+Y²), 2y/(1+y²). The last expression uses monotonicity of (u+v)/(1+uv) on [0,1]². Marginals reset to zero and Y resets to one.

These bounds also hold after pooling. For the ion objective use negativity ≥ Bell overlap − 1/2, since the partial transpose of the Bell projector has operator norm 1/2. For BBM92 use error upper bounds (1−x)/2 and (1−z)/2. Binary entropy is increasing up to 1/2. The implementation rounds each error up to k/1000 and bounds 1000 times the entropy from above by the bit length of the integer part of 1000^1000 / (k^k (1000−k)^(1000−k)). Divide the resulting nonnegative reward lower bound by the mean time upper bound in seconds.

## Decision and audit

The comparison uses rational arithmetic with conservative rounding of stored model inputs and intermediate bounds. The reported floats are rounded outwards. Exclude only when the upper bound is strictly below 0.999 times the largest witness lower bound, preserving the plot's 0.1% tie window. This factor is independent of the convergence threshold. Without a positive witness, retain the candidate. Previously completed rows are always preserved.

Each grid exports `exclusions.csv` with the panel, hardware, protocol, cutoff, expanded leaf count, ceiling, comparator tree, comparator cutoff and lower bound. Rates are bits/s for metropolitan and negativity/s for ions. Repeated rows across panels and refinements share a single decision. The per-proposal supplementary tables carry both bounds. Original coverage and horizon columns on excluded rows refer to earlier incomplete attempts. Do not use these as evidence of convergence.

Recheck with `python -m pytest -q script/paper/toward-resolution/test_rate_bounds.py`. Tests compare analytic bounds with saved grid scores as a regression check. The guarantee relies on the assumptions and inequalities above.

## Dynamic updates

Resolution restores eligible main-sweep proposals from validated two-horizon checkpoints before it decides which retries to queue. Each hardware point has its own bound. At most one evaluation per worker is in flight. After each completion, the coordinator tests the new protocol as a comparator and checks pending candidates against the strongest lower bound before dispatch. Work already in flight finishes normally. Refinement-only rows cannot set the main-sweep bound.

When the bound improves, the final export also checks previously unresolved rows, including attempts that used the entire horizon. Their raw checkpoints remain intact. The progress counter counts newly skipped work, while the exported certificates include earlier unresolved rows that can now be excluded. After the launcher exits, rerun with `--check` to rebuild the comparison from the saved results without starting simulations. The order of worker completions can change how many candidates finish before exclusion becomes possible.

The [exploratory search](../toward-better-optimization/README.md) uses the same analytic proof. Its one-horizon scores identify candidate comparators only. A certificate applies to the overall optimum at the hardware point, including the fixed controls. It gives no guarantee about the accuracy of a screened score.
