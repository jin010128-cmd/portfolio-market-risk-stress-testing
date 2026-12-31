# Portfolio risk committee brief

**As of 2024-12-31 | USD hypothetical reference portfolio | HISTORICAL-MIRROR**  
NAV: $10,000,000. Asset-price observations are not realized returns of any actual account.

## Decision required
1 of 4 illustrative controls breach. Escalate breaches to a simulated risk committee; verify positions, valuation and inputs before any risk decision. Compare a 10 percentage-point cash counterfactual without representing an approved trade. Selected model: **Filtered historical**, using 2018–2020 validation only. Validation coverage rule satisfied: **True**. If false, the score-based fallback is provisional and demands review regardless of holdout results.

| Metric | Actual | Limit | Status |
| --- | --- | --- | --- |
| 1-day 99% VaR | 1.26% | 1.75% | PASS |
| 1-day 97.5% ES | 1.31% | 2.25% | PASS |
| Worst listed stress incl. exit cost | 19.80% | 8.00% | BREACH |
| Largest positive vol contribution share | 42.93% | 60.00% | PASS |

## Model validation (2021–2024 only, 99% one-day)
| Model | n | Breaches | Expected | Exact coverage p | Independence p | Pinball (bp) |
| --- | --- | --- | --- | --- | --- | --- |
| EWMA Gaussian | 1005 | 22 | 10.05 | 0.001 | 0.321 | 1.9 |
| Filtered historical | 1005 | 10 | 10.05 | 1.0 | 0.654 | 1.852 |
| Historical | 1005 | 8 | 10.05 | 0.634 | 0.72 | 2.259 |

Expected violations are n × 1%; an exact binomial test checks frequency, not clustering, and independence p-values are asymptotic. The conditional ES severity comparison in the CSV is descriptive, not a formal ES backtest. Low violation counts imply limited power. No test passing establishes model adequacy.

![Holdout VaR](holdout_var.svg)

## Joint stress losses
| Scenario | Type | Net loss | Loss USD |
| --- | --- | --- | --- |
| GFC repricing | historical | 16.95% | $1,694,834 |
| COVID-19 liquidation | historical | 16.69% | $1,669,189 |
| 2022 inflation / rate shock | historical | 13.68% | $1,368,007 |
| Equity crash / flight to quality | hypothetical | 11.85% | $1,185,250 |
| Rates +200bp / spread +200bp | hypothetical | 11.85% | $1,185,250 |
| USD surge / EM risk-off | hypothetical | 7.60% | $760,250 |
| Joint drawdown / diversification breakdown | hypothetical | 19.80% | $1,980,250 |

![Stress losses](stress.svg)

Historical windows have different durations; these are revaluation episodes, not comparable daily VaR probabilities. Exit cost is a stipulated one-way full liquidation add-on, not observed market bid/ask or a liquidity model. The historical 10-session worst static-position loss is 16.15% (2008-09-26 to 2008-10-10), excluding exit cost. The stress loss limit applies to the listed scenarios, not every conceivable scenario.

## Risk concentrations and counterfactual
500-day annualized ex-post volatility: 7.32%; hypothetical correlation blend toward +1 increases it to 9.26% with marginal variances unchanged. See signed Euler contributions in the CSV; diversification can produce negative contributions. Positive risk shares normalize positives only (not signed risk shares).

| Case | 99% VaR | 97.5% ES | Worst stress |
| --- | --- | --- | --- |
| Baseline | 1.26% | 1.31% | 19.80% |
| 10% cash counterfactual | 1.10% | 1.12% | 16.84% |

The cash counterfactual shifts five percentage points from each equity ETF into zero-return USD cash. It omits cash carry, taxes, market impact and opportunity cost, and is not selected by performance optimization. If residual stress still breaches, repeat the risk review rather than declaring success. Holding the exit-cost add-on fixed, scaling the worst scenario's joint market shocks linearly to 0.40× reaches the illustrative limit; this is a reverse-stress heuristic, not scenario likelihood.

## Operational response
1. Same day: market risk analyst checks data quality, limit definitions and P&L reconciliation; notify desk and risk manager of breaches.
2. Next review: desk explains positions and proposes alternative hedges/reductions; treasury checks liquidity and funding; independent model validation checks calibration and clustering.
3. Risk committee decides on temporary limit exception or remediation deadline, tracks owner and recalculates all limits; no automated trading. Record scenario assumptions and approvals.

## Scope
Weights, NAV, limits, scenario shocks, exit costs and response owners are illustrative. Daily forecast losses use hypothetical daily target-weight rebalancing at constant notional; stress uses static endpoint positions, no rebalancing within event. No derivatives, leverage, margin, intraday liquidity, security-level rates/FX or actual booked positions. See README for price provenance and reproduction.
