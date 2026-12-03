# Five node repeater analyses

The two hardware models point to different protocol choices. DEJMPS drove the secret-key-rate gain in the 20 km metropolitan model. In the 40 km trapped-ion model, a readiness-time cutoff recovered positive pooled negativity with balanced swapping alone. The hardware and the objective both change across these simulations. The clearest comparisons for the paper are the controlled policy changes within each model.

## Metropolitan secret key rate

The 20 km case uses four 5 km hybrid baseline spans, 35 µs attempt slots, and the uniform reference memories. [Metropolitan hardware setup from manuscript revision `e08706c`](metropolitan-skr/metropolitan-hardware-setup.pdf)

With cutoffs disabled, distilling all four elementary links and both intermediate links once yielded **11.83 bits/s**, compared with **4.82 bits/s** for the best swap-only schedule in the same no-cutoff enumeration. All 640 schedules converged. In the distilling schedule, a 107.625 ms uniform cutoff raised the rate to **11.85 bits/s**, a gain of **0.17%**. [Metropolitan cutoff comparison](metropolitan-skr/metropolitan-cutoff-comparison.pdf)

The 500-proposal grid Bayesian search recovered the same protocol and cutoff as the best converged grid candidate. The free-cutoff search recovered the same protocol at **11.846 bits/s**. These single-seed results can support the search-method comparison. The checkpoints are under `results/x_state_gp/metropolitan-500/`. The PDF reports the earlier 100-proposal searches.

## Trapped ion negativity

The 40 km case uses four copies of the measured 10 km calcium-ion link at the 2.5% excitation operating point. The reference simulation uses 5 ms bins. [Trapped-ion hardware setup from the current manuscript](trapped-ion-negativity/trapped-ion-hardware-setup.pdf)

At the reference elementary fidelity of 0.9165, balanced swapping with a **100 ms** uniform cutoff yielded pooled negativity **0.0418** at **3.28 × 10⁻⁶ s⁻¹** with 0.5 ms simulation bins. The mean delivery time was **3.55 hours**. The same cutoff gave **3.16 × 10⁻⁶ s⁻¹** at 1 ms resolution. [Cutoff and fidelity sweeps](trapped-ion-negativity/cutoff-and-fidelity.pdf)

With cutoffs disabled, all **150** evaluations of the 30 selected balanced schedules at five source fidelities converged to zero pooled negativity. At the reference fidelity, applying the same 135 ms inner and 55 ms final cutoffs at 5 ms resolution gave **1.71 × 10⁻⁶ s⁻¹** for swapping alone and **9.80 × 10⁻⁸ s⁻¹** for the best converged DEJMPS schedule. The finite-cutoff rankings are best-found results, with 1,564 of 6,400 candidates converged in the reference grid. [No-cutoff control](trapped-ion-negativity/cutoff-and-fidelity-no-cutoff-control.pdf) · [Matched-cutoff comparison](trapped-ion-negativity/cutoff-and-fidelity.pdf)

## Earlier QCNC baseline

- [QCNC scenario C hardware setup](five-node-baseline/qcnc-scenario-c-hardware-setup.pdf) combines the original hardware table from manuscript revision `1f33dbb` with the saved real-X settings for the 200 km rerun.
- [Five-node research brief](five-node-baseline/five-node-research-brief-2026-11-28.pdf) covers the real-X rerun of the QCNC scenario and its fidelity and noise sweeps.
- [Cutoff intuition](five-node-baseline/cutoff-intuition.pdf) shows analytical examples and an interim snapshot of the five-node search.
