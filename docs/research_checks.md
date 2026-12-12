# Research checks and final figures

## Numerical and implementation audit

| Check | Result |
| --- | --- |
| [Merton price and risk-neutral drift](../assets/results/final_checks/merton_checks.json) | Across 147 grid points, the maximum difference from the independent share-numeraire price was $3.4 × 10⁻¹⁴ per $100 of spot. The maximum finite-difference delta error was 3.3 × 10⁻⁹. The near-zero-strike call recovered the compensated forward. |
| [Heston and Bates bounds](../assets/results/final_checks/calibration_bounds.csv) | Frozen Heston hit the upper bounds on mean reversion and volatility of variance. Both moved off the bounds in the wider fit. Frozen Bates hit the upper mean-reversion bound and the lower log-jump dispersion bound. In the wider fit, log-jump dispersion again hit its lower bound. |
| [Calibration fit scores](../assets/results/final_checks/calibration_bound_fits.csv) | Wider bounds reduced midpoint RMSE from 20.25 to 19.45 bp of forward for Heston and from 19.04 to 18.62 bp for Bates. All four Feller ratios were below one. This indicates boundary accessibility for the pricing variance diffusion. The primary simulation continues to use the frozen calibrations. |
| [Transaction costs](../assets/results/final_checks/fee_checks.csv) | The independent baseline ledger check recovered the same 2 bp commission across every cohort with executed trades. |
| [Synchronisation and hedge RMS](../assets/results/final_checks/metric_checks.csv) | The direct pairwise correlation calculation and self-financing ledger reconstruction reproduced the reported metrics. The synchronisation denominator includes all 2,415 pairs. A pair with a constant series contributes zero. Hedge RMS uses hourly per-agent marked P&L changes divided by opening underlying option notional. |

## Market outcomes

At baseline depth and the frozen 4% hourly log-return cap, the Merton book had the strongest common-state short gamma. Its local sensitivity was 8.66 BTC of delta per 1% move, versus 6.88 BTC for BS and 6.74 BTC for Leland. The own-state Merton estimate was 8.64 BTC, so differences in pre-shock state explain little of that gap. This fixed-state derivative measures one part of the feedback mechanism.

The cap sensitivity ran 4,500 markets. The original BS, mixed BS/Heston and Heston drawdown ranking held across all five caps at baseline depth. Merton's mean shock-window drawdown rose from 7.23% at a 2% cap to 9.22% at an 8% cap. At the 4% cap, Merton was capped in 2.03% of shock-window hours and 21.27% of all post-burn hours. Even with an 8% cap, 14.16% of its post-burn hours were capped. Its long-run dynamics depend materially on this auction constraint.

The fully heterogeneous market averaged 7.803% baseline drawdown. It had 38.56 bp more drawdown than BS and 26.45 bp more than the BS/Heston mix. Its difference from the average of its seven constituent homogeneous arms was −1.85 bp (95% interval −4.60 to +0.91 bp). The average comparison includes the Merton arm, whose drawdowns were larger. The frozen BS/Heston confirmatory tests retain their original results.

## Full-subset analysis

The exploratory study includes 127 nonempty model subsets, five liquidity levels, and 50 matched seed blocks. The [run table](../assets/results/final_checks/diversity_runs.csv) includes actual Shannon entropy. The [composition table](../assets/results/final_checks/diversity_combinations.csv) compares each mixed market with the weighted constituent average and the best constituent by homogeneous mean drawdown. The [level estimates](../assets/results/final_checks/diversity_levels.csv) pool compositions within each seed. The [regression](../assets/results/final_checks/diversity_regression.csv) uses seed fixed effects and 50 seed clusters. Pair effects are deviations from an additive model for the same constituent weights.

At baseline liquidity, mean drawdown was within 2.25 bp of the matched homogeneous average at every diversity level. Every pooled 95% interval below spans zero. None of the 120 mixtures had a lower baseline mean drawdown than its own best homogeneous constituent.

Across all five depths, one mixture had a lower point estimate than its best constituent. Merton and BS + ML were −3.71 bp at the lowest depth, with an interval of −95.56 to +88.14 bp. No best-constituent comparison had an interval wholly below zero.

| Models per market | Subsets | Mean drawdown | Paired difference from constituent average (bp) | Pointwise 95% interval (bp) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 7 | 7.822% | Reference | |
| 2 | 21 | 7.810% | −1.17 | −3.16 to +0.82 |
| 3 | 35 | 7.805% | −1.67 | −3.97 to +0.64 |
| 4 | 35 | 7.800% | −2.14 | −4.57 to +0.29 |
| 5 | 21 | 7.803% | −1.91 | −4.54 to +0.73 |
| 6 | 7 | 7.800% | −2.25 | −4.93 to +0.43 |
| 7 | 1 | 7.803% | −1.85 | −4.60 to +0.91 |

The largest estimated pair improvement over its constituent average was −5.42 bp for Leland and Merton, with a pointwise interval of −13.38 to +2.54 bp. The same pair had 81.57 bp more drawdown than Leland alone. In the model-share regression at baseline depth, the linear entropy coefficient was −9.72 bp (−20.05 to +0.61 bp) and the squared term was +4.58 bp (+0.24 to +8.91 bp). These exploratory estimates do not establish an optimal diversity level.

## Final figures

| Figure | Source table |
| --- | --- |
| [Calibration bounds](../assets/figures/calibration_bounds.png) | [Frozen and wider fits](../assets/results/final_checks/calibration_bound_fits.csv) |
| [Own-state and common-state gamma](../assets/figures/gamma_exposure.png) | [Gamma comparison](../assets/results/final_checks/gamma.csv) |
| [Return-cap sensitivity](../assets/figures/return_cap_sensitivity.png) | [Cap results](../assets/results/final_checks/return_cap.csv) |
| [Seven-model mixed market](../assets/figures/mixed_seven.png) | [Matched contrasts](../assets/results/final_checks/mixed_seven.csv) |
| [Comparison by diversity level](../assets/figures/diversity_levels.png) | [Composition and level estimates](../assets/results/final_checks/diversity_combinations.csv) |
| [All two-model interactions](../assets/figures/pairwise_diversity.png) | [Pair contrasts](../assets/results/final_checks/diversity_combinations.csv) |
