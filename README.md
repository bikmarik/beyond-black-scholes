# Beyond Black–Scholes

A BTC agent-based market testing how option hedging rules affect shock drawdowns and order synchronisation. Spot prices arise from auctioned order flow. The seven approaches share the same option book, execution rules, and random drivers.

## Run

From the repository root with Python 3.10 or later:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m src.experiment --workers 4
python -m src.figures
```

The included extracts let the experiment run offline. See [data provenance](data/README.md) and the [experimental protocol](assets/protocol.md). Each worker handles independent seed blocks. A full run records one complete agent ledger by default. Pass `--ledger all` for full individual tapes across all 50 blocks, which require several GB. The small public example stores aggregate paths from the first block.

Run the numerical audit, cap sensitivity and full combinatorial follow-up with:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m src.robustness --workers 4
python -m src.diversity --workers 4
python -m src.final_figures
```

See the [research checks and final figures](assets/research_checks.md).

## Results

The expanded experiment ran 2,250 markets across seven single-model arms, a mixed Black–Scholes/Heston arm, and a static-hedge control. Each arm ran at five liquidity settings with 50 independent seed blocks. A run contains 200 agents and 2,000 hourly auctions.

| Category | Approach | Pricing input or rule | Mean drawdown at baseline depth |
| --- | --- | --- | ---: |
| Classical analytical | Black–Scholes | Fixed volatility within each valuation, refreshed between auctions | 7.42% |
| Classical analytical | Leland | Transaction-cost adjustment for discrete delta hedging | 7.35% |
| Advanced stochastic | Heston | Stochastic variance | 7.66% |
| Advanced stochastic | Merton | Constant diffusion with lognormal jumps | 9.09% |
| Advanced stochastic | Bates | Stochastic variance with lognormal jumps | 7.77% |
| Data-driven | BS + GARCH | Conditional variance forecast from observed spot returns | 7.62% |
| Data-driven | BS + ML | Constrained regression on market price residuals | 7.84% |

These are exploratory comparisons. Leland produced the lowest mean drawdown among the seven at baseline depth. Merton had the largest paired increase from BS, at +167.50 bp (pointwise 95% CI +132.45 to +202.55 bp). Leland’s paired difference was −6.49 bp (−7.55 to −5.42 bp). Its hourly hedge P&L RMS difference was −0.17 bp of option notional (−0.23 to −0.12 bp).

On the Binance holdout, GARCH's one-hour QLIKE was −9.610, compared with −9.513 for the original EWMA variance forecast. Within the single Deribit snapshot, leave-one-expiry-out RMSE was 90.22 bp of forward for BS + ML and 94.19 bp for flat BS. The improved option-price fit coincided with higher simulated drawdown for BS + ML. The Heston, Merton, and Bates calibrations reached parameter bounds. The single options snapshot limits the estimation of jumps and the validation of the price correction.

### Original hypotheses

| Baseline comparison | Estimated effect | Pointwise 95% CI |
| --- | ---: | ---: |
| H1 drawdown, Mixed minus BS | +12.11 bp | +8.47 to +15.75 bp |
| H1 drawdown, Mixed minus Heston | −12.04 bp | −15.78 to −8.30 bp |
| H2 order correlation, Mixed minus BS | −0.000062 | −0.000217 to +0.000093 |
| H2 order correlation, Mixed minus Heston | −0.000014 | −0.000146 to +0.000117 |
| H3 change in mixed-market benefit, low minus high depth | −0.29 bp | −1.89 to +0.88 bp |

None of the three hypotheses was supported at familywise 5%. All Holm-adjusted hypothesis p-values were 1.00. The mixed mean stayed between the BS and Heston means at all five depths. At baseline depth, mean drawdown was 7.54% for mixed and 4.93% for static. The holdout and all simulated arms showed positive lag-1 absolute-return autocorrelation. Simulation medians had lower excess kurtosis than the holdout.

| Graph | Contents |
| --- | --- |
| [Seven-model comparison](assets/figures/model_comparison.png) | Drawdown and hedge P&L RMS differences by model family |
| [Shock response](assets/figures/shock_response.png) | Drawdown distributions and the first matched block |
| [Liquidity sensitivity](assets/figures/liquidity_sensitivity.png) | Paired drawdown differences and intervals at all five depths |
| [Auxiliary hypotheses](assets/figures/auxiliary_hypotheses.png) | Order correlation and low-versus-high depth contrasts |
| [Leland comparison](assets/figures/leland_comparison.png) | Paired drawdown and hedge P&L RMS effects across all five depths |
| [Holdout validation](assets/figures/holdout_validation.png) | BTC return tails and volatility clustering |
| [Deribit calibration](assets/figures/deribit_calibration.png) | Midpoint fit and option-price residuals |

The CSV outputs contain [all run-level outcomes](assets/results/runs.csv), [model comparisons across five depths](assets/results/model_comparison.csv), [component tests](assets/results/contrasts.csv), [Holm-adjusted tests](assets/results/hypotheses.csv), and [holdout statistics](assets/results/validation.csv). Use the [calibration record](assets/results/calibration.json) to check parameter values and input hashes. The ledger records auction prices and executions in chronological order. Market columns follow liquidity and then the order in `composition`. Agent columns follow fundamentalists, momentum traders, noise traders, and hedgers. Ledger P&L is relative to opening capital.

OpenAI Codex generated the implementation, tests, and figures. The source modules and protocol cite the research informing their design.
