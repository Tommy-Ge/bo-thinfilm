# bo-thinfilm: Bayesian optimisation for few, expensive, noisy experiments

> **Status (2026-12-04):** first complete version. The thin-film objective is a hand-made stand-in, and its dimension, ranges and budget are placeholders until they are matched to published autonomous-synthesis experiments (see Open items).

Autonomous thin-film synthesis can afford only tens of experiments, and each measurement is noisy. This project asks how many experiments Bayesian optimisation (BO) actually saves over random search or a Latin-hypercube design in that regime, and **when the saving disappears**.

Everything is written from scratch in NumPy/SciPy: a Gaussian process with an ARD Matérn-5/2 kernel, hyperparameters fitted by maximum marginal likelihood with an analytic gradient, and expected improvement (EI) and lower confidence bound (UCB) acquisition. scikit-learn is used only in the tests, as a reference. All 840 runs take about 2.5 minutes on a laptop (`make all`, 9 worker processes).

## Claims checked

Regret is the noiseless objective value of the **recommended** point minus the true minimum. The recommended point is the tried point with the lowest *observed* value, i.e. what an experimenter would pick. "Good enough" means regret ≤ 0.1. Every setting has 20 independent runs per method. p-values are two-sided Mann–Whitney tests on final regret.

| Claim | Verdict | Evidence |
|---|---|---|
| The GP is implemented correctly | ✅ The kernel matches scikit-learn to 1e-12. With fixed hyperparameters, the posterior mean and standard deviation match to 1e-6, and the negative log marginal likelihood equals scikit-learn's to 1e-6. The analytic gradient matches finite differences. The fitted likelihood is at least as good as scikit-learn's optimiser finds | `tests/test_bofilm.py` |
| BO needs far fewer experiments than random search on standard test functions | ✅ Branin (noise 0.1, 30 experiments): EI final regret 0.021 vs 0.909 for random (p = 9e-8). EI is good enough after a median of 18 experiments in every run; random gets there in 1 run of 20. Hartmann-6 (noise 0.02, 60 experiments): EI 0.057 and UCB 0.035 vs random 1.56 (p ≤ 2e-7); BO is good enough in 60% of runs, random in none | B1, `figures/b1_regret.png` |
| A Latin-hypercube design beats random search | ❌ Not detectably: p = 0.36 (Branin), 0.74 (Hartmann-6), 0.21–1 (thin film) | B1, B2 |
| BO saves experiments on the thin-film objective | ✅ at low noise (sd 0.05): UCB final regret 0.013 and EI 0.087 vs random 0.179 (p = 2e-6, 1e-4). Within 40 experiments, UCB is good enough in 95% of runs and EI in 80%, vs 20% for random. ⚠️ UCB beats EI here (p = 0.006). EI's best tried point is as good (median regret 0.018), but EI does not sample near it often enough for the noisy data to single it out | B2, `figures/b2_regret.png` |
| The saving survives realistic noise | ⚠️ **Mostly not, within 40 experiments.** Noise sd 0.15: EI 0.136 vs random 0.190 (p = 0.022), UCB not significant. Noise sd 0.3: EI 0.248 vs random 0.404 (p = 0.057). With a GP-based pick for every method, EI and LHS are indistinguishable (0.24 vs 0.21, p = 0.44). See finding 1 | B2 |
| A GP that wrongly assumes noiseless data hurts BO | ❌ Not in the final result: EI with a fitted vs a fixed near-zero noise variance gives p = 0.49, 0.64 and 0.90 at the three noise levels. ⚠️ The wrong model is badly calibrated: its 95% predictive intervals cover only 57–71% of new observations once it has 24+ points, vs 83–88% with fitted noise | B3, `results/summary.md` |
| The GP is overconfident when it has few points | ✅ With 8–15 observations, the 95% predictive interval covers 61% of the next observation (EI and UCB pooled). The mean z-score is +2.15: the new value is usually *worse* than predicted. With 24–39 observations, coverage is 87% and mean z is +0.43 | B2 calibration table |
| Spending part of the budget on replicate measurements closes that gap | ❌ No. With the total fixed at 40 measurements, no strategy beats plain EI at any noise level. Strategies tried: 31 EI + re-measuring the GP's 3 best points 3 times; 30 EI + 5 × 2; every point measured twice (20 points). The closest is p = 0.06, and that strategy is *worse*. Measuring every point twice clearly hurts at low noise (final regret 0.168 vs 0.087, p = 4e-5) and does not help at high noise (0.232 vs 0.248, p = 0.95). See finding 4 | B5, `figures/b5_replicates.png` |
| BO's advantage shrinks as irrelevant dimensions are added | ✅ but it stays large. Branin hidden in D dimensions (D − 2 irrelevant, 40 experiments): EI final regret 0.008 (D = 2), 0.054 (D = 6), 0.051 (D = 10). The good-enough rate falls from 100% to 75% to 65%, and the advantage over random stays significant (p ≤ 3e-5). Random search is unaffected by D, as it should be (0.57–1.13, overlapping IQRs) | B4, `figures/b4_dimension.png` |

## What did not go the way the usual story suggests

1. **With noise, the bottleneck moves from finding a good point to recognising it.** At noise sd 0.15, EI still *tries* better points than random (median best-tried regret 0.086 vs 0.178, p = 0.0013). But the gap between the best point tried and the point the data recommend grows with noise: a median of 0.011 at sd 0.05, 0.037 at 0.15 and 0.111 at 0.3. A GP-based pick (lowest posterior mean among tried points) helps random and LHS more than BO, e.g. random 0.404 → 0.324 at sd 0.3, but does not close the gap. Replicate measurements do not close it either (finding 4).
2. **A wrong noise model leaves the optimisation result intact but the uncertainty estimates wrong.** Anyone who uses the GP's error bars, for example to decide when to stop, would be misled. The final regret would not show it.
3. **The GP's early errors are biased, not just wide.** The acquisition function chooses points where the model is optimistic, so new observations come out worse than predicted (mean z +2.15 with 8–15 points). This is a selection effect, and it fades as data accumulate.
4. **A confirmation round cannot fix finding 1, for two reasons.** (B5)
   - The confirmation candidates are the tried points with the lowest GP posterior mean. At noise sd 0.15–0.3, the best point actually tried is among the GP's top 3 in only 10–30% of runs, and among its top 5 in 35–60% (vs 75–95% at sd 0.05). Re-measuring the wrong shortlist cannot find it.
   - Within the shortlist, EI has clustered its samples so tightly that the candidates are nearly equal. The median gap in true value between the best and second-best candidate is 0.003–0.07. The standard deviation of each candidate's averaged measurements is 0.025–0.17. Picking among them is close to a coin flip, but a wrong pick also costs little.

   Telling apart two points that differ by Δ, at about two standard errors, needs roughly 8(σ/Δ)² measurements of each. At σ = 0.15 and Δ = 0.01 that is about 1800, far beyond any thin-film budget. Within 40 experiments, the residual gap is effectively irreducible. By contrast, LHS points are spread out, so their GP shortlist contains the best tried point in 85–100% of runs. But LHS's best tried point is worse in the first place (median regret 0.192 vs 0.088–0.157 for EI).

## Setup

| ID | Objective | Dim | Noise sd | Budget (initial LHS) | Methods |
|---|---|---|---|---|---|
| B1 | Branin; Hartmann-6 | 2; 6 | 0.1; 0.02 | 30 (5); 60 (12) | EI, UCB, random, LHS |
| B2 | synthetic thin film | 4 | 0.05, 0.15, 0.3 | 40 (8) | EI, UCB, random, LHS |
| B3 | synthetic thin film | 4 | 0.05, 0.15, 0.3 | 40 (8) | EI with the GP noise fixed at 1e-6 |
| B4 | Branin in D dims | 2, 6, 10 | 0.1 | 40 (D + 1) | EI, random |
| B5 | synthetic thin film | 4 | 0.05, 0.15, 0.3 | 40 measurements in total | 31 EI + 3×3 confirmation; 30 EI + 5×2; 20 EI points × 2 replicates; 31 LHS + 3×3 (baselines: B2's EI and LHS) |

**The thin-film objective is synthetic.** It is a hand-made function, not a physical model and not fitted to any data. It mimics qualitative features of a growth window: low crystallinity at low temperature, dopant segregation at high temperature, an optimal oxygen pressure that rises with temperature (a narrow diagonal valley), a dopant solubility limit, and a weakly relevant laser fluence. Inputs are scaled to [0, 1]⁴; the nominal physical ranges are T = 300–800 °C, log₁₀ pO₂ = −6 to −1 Torr, fluence 1–3 J/cm² and dopant fraction 0–0.1. The output is log₁₀ resistivity with an arbitrary offset. Its minimum, 0.181, lies inside the cube, and only 0.78% of the cube is within 0.1 of it. The formula is in `src/bofilm/objectives.py`.

**BO details.** Inputs are in [0, 1]^d and outputs are standardised. Hyperparameters are fitted from 3 starting points with L-BFGS-B, within bounds: length scales 0.01–10, signal variance 1e-3–100, noise variance 1e-6–1. EI uses the lowest posterior mean at the tried points as the incumbent. UCB minimises mean − 2·sd. The acquisition is maximised over 2000 random candidates, and the best 5 are polished with L-BFGS-B. EI and UCB share each run's initial design.

## Running

```bash
make setup   # uv venv + editable install (scikit-learn only for tests)
make test
make quick   # 3 runs per setting, writes *_quick files
make all     # tests + 20 runs per setting + figures + results/summary.md
.venv/bin/python scripts/run_all.py --exp b2 b3   # only some experiments
```

## Layout

```
src/bofilm/gp.py           GP: Matérn-5/2 ARD kernel, NLL + analytic gradient, fit, predict
src/bofilm/acquisition.py  EI, LCB, acquisition optimisation
src/bofilm/objectives.py   Branin, Hartmann-6, embedded Branin, synthetic thin film
src/bofilm/loop.py         BO / random / LHS loops, regret bookkeeping, GP-based pick
scripts/run_all.py         experiments in parallel -> results/*.json
scripts/report.py          results -> figures/*.png, results/summary.md
```

## Open items

- Match the thin-film dimension, input ranges, noise level and budget to published autonomous thin-film synthesis experiments.
- EI here uses the plain incumbent. Try a noise-aware variant (noisy EI, or an incumbent that accounts for noise), which targets exactly the weakness in finding 1.
- UCB uses a fixed β = 4; compare with the schedule of Srinivas et al. (2010).
- Batch BO (several samples per round), if the real setup grows several films at once.
- Finding 4 says the shortlist, not the final pick, is the weak point. A ranking-and-selection rule that chooses which points to re-measure by their probability of being the best might do better than "the GP's top k".
