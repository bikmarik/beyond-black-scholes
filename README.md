# Beyond Black–Scholes

**Model diversity and endogenous systemic risk in cryptocurrency markets**

Does using a mix of option-hedging models limit market losses after a shock? In our simulated BTC market, mixing models slightly reduced the synchronisation of hedge orders. We found no clear reduction in post-shock drawdown. At baseline liquidity, **none of the 120 mixtures beat its best single-model constituent** on mean drawdown.

[Run data](assets/results/final_checks/diversity_runs.csv) · [Results by composition](assets/results/final_checks/diversity_combinations.csv) · [Numerical checks](docs/research_checks.md) · [Reproduction instructions](#reproduce-the-results)

## Experiment

We tested all 127 nonempty subsets of seven hedging models. Seven markets use one model each and 120 mix two or more. Five market depths (0.65×, 0.80×, 1.00×, 1.25× and 1.50×) and 50 independent seed blocks give **31,750 runs**.

Each run has 200 traders and 2,000 hourly auctions. We split 70 option writers as evenly as possible across the selected models. Markets within a seed block share the same shocks, option book and opening hedges. Every trader pays two basis points per executed trade. Orders move the BTC clearing price, which changes the next round of hedges.

At auction 501, a negative shock hits the fundamental signal. Over the 72 auctions starting with that announcement, we measure the worst loss from the pre-shock close, the mean correlation of signed hedge orders across all 2,415 writer pairs and the root mean square (RMS) of hourly hedge P&L changes.

### Data and calibration

- We use hourly Binance BTCUSDT returns from July–December 2023 to estimate variance dynamics and GARCH parameters. Median hourly volume sets baseline market depth. We reserve January–June 2024 for [validation](assets/figures/holdout_validation.png).
- We fit pricing variance, jump parameters and the learned price correction to 144 Deribit quotes across seven expiries from 1 December 2023. A single snapshot limits how precisely we can estimate jump behaviour.

See the [data sources](data/README.md), [input hashes](data/source_manifest.json) and [calibration estimates](assets/results/calibration.json).

## Results

### Single-model markets

| Model | Hedging rule | Baseline drawdown | Order correlation | Hedge P&L RMS (bp) |
| --- | --- | ---: | ---: | ---: |
| Black–Scholes (BS) | Volatility refreshed between auctions | 7.418% | 0.739315 | 11.977 |
| Leland | Transaction-cost adjustment for discrete hedging | 7.353% | 0.739107 | 11.803 |
| Heston | Stochastic variance | 7.659% | 0.739268 | 12.635 |
| Merton | Constant diffusion with lognormal jumps | 9.093% | 0.747946 | 22.586 |
| Bates | Stochastic variance with lognormal jumps | 7.770% | 0.739734 | 12.889 |
| BS + GARCH | Conditional variance from spot returns | 7.619% | 0.743084 | 12.488 |
| BS + ML | Learned correction to the Black–Scholes option price | 7.842% | 0.741555 | 13.106 |

Each row averages 50 matched runs at baseline depth (1.00×). Hedge P&L RMS uses basis points (bp) of opening underlying notional.

### Model diversity

For each mixture, we compare its outcome with a weighted average of its constituent models trading alone at the same depth and seed. The weights are the actual shares of writers using each model. A negative difference means the mixture has a lower value than this benchmark. At baseline depth, the [seven-model market](assets/figures/mixed_seven.png) averaged 7.803% drawdown, compared with 7.822% for its weighted benchmark and 7.353% for Leland alone.

![Drawdown differences by number of hedging models and liquidity](assets/figures/diversity_levels.png)

The paper’s exploratory tests give all 120 mixtures equal weight within each of the 50 independent seed blocks. H1 and H2 use left-tailed paired *t* tests at baseline depth. For H3, we subtract the drawdown effect at 1.50× depth from the effect at 0.65× and use a studentised bootstrap with 19,999 block resamples. Intervals are two-sided and pointwise. We apply Holm’s correction to the three one-sided *p*-values.

| Hypothesis | Effect | 95% interval | Holm-adjusted *p* |
| --- | ---: | ---: | ---: |
| **H1** Lower drawdown | −1.80 bp | [−4.13, 0.54] bp | 0.1292 |
| **H2** Lower order correlation | −0.001343 | [−0.001746, −0.000940] | 2.92 × 10⁻⁸ |
| **H3** Larger drawdown reduction at low liquidity | −14.65 bp | [−36.20, 6.98] bp | 0.1292 |

Only H2 passed the 5% familywise threshold. The decrease was small relative to a typical order correlation of 0.74. Among the 57 mixtures without Merton, order correlation still fell by 0.00049, while the H3 estimate changed sign to +6.79 bp. These results depend on the fixed short option book and the auction’s limited capacity.

[Results by mixture size](assets/results/final_checks/diversity_levels.csv) · [Composition regressions](assets/results/final_checks/diversity_regression.csv) · [Return-cap sensitivity](assets/figures/return_cap_sensitivity.png)

## Reproduce the results

Use Python 3.10 or later. Run these commands from the repository root in a POSIX shell. Once you install the dependencies, the included exchange extracts support offline runs. The examples write to `build/` to preserve the published outputs.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

### Rebuild from saved runs

This route uses the archived robustness and diversity runs to rebuild four diversity tables. The two plotting commands read the archived tables and render all 13 figures in PNG and SVG.

```sh
python -m src.diversity --reuse-runs assets/results/final_checks/diversity_runs.csv --output build/diversity
python -m src.figures --output build/figures
python -m src.final_figures --output build/figures
```

### Run the simulations from the exchange extracts

The robustness run checks pricing and ledgers, varies the return cap and supplies nine of the 127 compositions. The diversity run simulates the remaining 118 and combines the results.

```sh
python -m src.robustness --workers 4 --output build/study
python -m src.diversity --workers 4 --followup build/study/robustness_runs.csv --output build/study
python -m src.final_figures --results build/study --output build/figures
```

The separate 2,250-run benchmark includes a static hedge control. Use it to regenerate the [calibration and validation tables](assets/results/) and benchmark figures. By default, the experiment saves one complete seed-block ledger. Adding `--ledger all` requires several gigabytes.

```sh
python -m src.experiment --workers 4 --output build/benchmark
python -m src.figures --results build/benchmark --output build/figures
```

### Reproduce the paper’s pooled tests

The paper supplement contains `analysis/exploratory_tests.py`, `results/all_compositions.csv` and a copy of the [run table](assets/results/final_checks/diversity_runs.csv) at `results/diversity_runs.csv`. From the supplement root, run `python analysis/exploratory_tests.py`. It writes the pooled tests to `results/exploratory_tests.csv` alongside block contrasts and depth estimates. Divide the H2 estimates and interval bounds by 1,000 to obtain the correlation units above.

The repository’s [benchmark tests](assets/results/hypotheses.csv) cover the Black–Scholes/Heston pair described in the [implementation protocol](docs/protocol.md). The pooled results above cover all 120 mixtures.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/`](src/) | Command-line entry points for data, experiments and figures |
| [`src/models/`](src/models/) | Option values, Greeks and volatility forecasts |
| [`src/estimation/`](src/estimation/) | Spot process and option model calibration |
| [`src/simulation/`](src/simulation/) | Auction, option book and shared settings |
| [`src/analysis/`](src/analysis/) | Inference, regressions and numerical audits |
| [`data/`](data/) | Exchange data extracts and provenance |
| [`assets/results/`](assets/results/) | Archived run tables and calibration outputs |
| [`assets/figures/`](assets/figures/) | Figures in PNG and SVG formats |
| [`docs/`](docs/) | Research checks and supporting documentation |
| [`tests/`](tests/) | Numerical and simulation tests |

OpenAI Codex generated the implementation, tests, and figures. The source modules and protocol cite the research informing their design.
