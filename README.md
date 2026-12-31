# Portfolio Market Risk & Stress Testing

**Independent quantitative risk portfolio case · 시장리스크 계량 및 스트레스 테스트 · 投资组合市场风险与压力测试**

How would a market-risk team measure a USD 10m hypothetical cross-asset book, validate a daily tail-risk model out of time, identify stress-limit breaches, and escalate a defensible remediation decision?

**[Read the risk committee brief](outputs/committee_brief.md)** · [Model methodology & limitations](docs/model_card.md) · [Data provenance](data/README.md) · [中文面试复盘](docs/interview_cn.md)

## Decision workflow

| Step | Deliverable |
|---|---|
| Position & data controls | Six fixed USD-listed ETF exposures; adjusted daily closes; exact date/NA/duplicate checks |
| Daily risk measurement | Rolling historical simulation, Gaussian EWMA, filtered historical simulation; 95%, 97.5%, 99% VaR / ES |
| Independent validation | Strictly lagged forecasts; 2018–2020 validation selection, 2021–2024 holdout; coverage, independence, pinball loss, tail severity diagnostic |
| Concentration & stress | Covariance/Euler risk contributions; correlation breakdown; 3 historical episodes, 4 hypothetical joint shocks, 10-session historical scan |
| Risk governance | Four illustrative risk limits, breach reasons/owners, review and escalation; reverse stress and a pre-specified cash counterfactual |

## Findings from the frozen historical-mirror run

This is a **hypothetical** book with fixed allocations, not actual P&L. Input: 4,280 adjusted-price observations through 2024-12-31 (4,279 daily returns) from a version-pinned third-party mirror, not a licensed institutional feed.

- At 99% confidence in the 1,005-session holdout, filtered historical simulation has **10 violations vs 10.05 expected**, versus 22 for Gaussian EWMA and 8 for unfiltered historical. Selected on validation only, not holdout. Coverage and independence tests cannot establish model adequacy.
- 2024-12-31 snapshot: selected-model 99% one-day VaR **1.26%** and 97.5% ES **1.31%** of NAV, below illustrative thresholds.
- Worst listed joint stress (including assumed liquidation add-on) is **19.80% / USD 1.98m**, breaching the illustrative 8% stress limit. The 10% cash counterfactual lowers it to **16.84%**, still a breach. Daily risk limit passes do not imply stress resilience.
- 12 local unit tests cover loss signs, tail math, forecast timing, model-selection isolation, transitions, Euler risk contribution and stress revaluation.

![Holdout daily VaR](outputs/holdout_var.svg)

![Stress loss comparison](outputs/stress.svg)

## Reference book
| ETF | Risk proxy | Target weight |
|---|---|---:|
| SPY | US equities | 30% |
| EEM | EM equities | 15% |
| IEF | US Treasury rates | 25% |
| HYG | high-yield credit and rates | 15% |
| GLD | gold | 10% |
| UUP | long USD index proxy | 5% |

The allocation, notional, limit levels, shock magnitudes and management responses are analyst-defined assumptions, not investor recommendations or actual firm's policy.

## Reproduce
Python 3.11, NumPy, pandas, SciPy, matplotlib. Use an authorized local price feed if the source is unavailable. No raw vendor prices redistributed.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/data.py snapshot --output data/prices.local.csv
python src/run.py --prices data/prices.local.csv --data-kind historical-mirror --out outputs
python src/robustness.py --prices data/prices.local.csv --out outputs/parameter_sensitivity.csv
```

For an **offline synthetic QA-only** run (results not comparable to historical run; separate output folder):
```bash
python src/data.py synthetic --output data/qa.csv
python src/run.py --prices data/qa.csv --data-kind synthetic --out outputs/qa
```

[Parameter robustness](outputs/parameter_sensitivity.csv) varies the lookback (250/500/750) and EWMA decay (.92/.94/.97), using validation-period diagnostics and snapshot risk only; baseline is not retuned.

The published evidence pack includes aggregate CSVs, model diagnostics, source/version/hash metadata and a committee report. Daily price and forecast series remain local. Latest-forecast target day is unspecified because no future realized observation is claimed.

## 中文简介
从风险计量到风险决策：使用2008–2024年六类ETF历史调整价的第三方快照，构建模拟组合；比较历史模拟、EWMA正态和过滤历史模拟，严格滞后滚动预测并按时间分段验证；以覆盖率、例外聚集、分位损失、风险贡献和联合压力测试支持限额预警，评估假设处置方案后再次检查是否超限。结果不是实盘、预测或监管资本测算。原始行情需按授权来源复核。

## 한국어 요약
미국 달러 기준 가상 멀티에셋 포트폴리오의 시장리스크 측정, 시계열 외표본 검증 및 스트레스 테스트를 수행한 개인 프로젝트입니다. 역사적 시뮬레이션, EWMA 정규모형, 필터링된 역사적 시뮬레이션을 비교하며, VaR 예외 빈도와 군집성, ES, 위험 기여도, 스트레스 한도 위반을 분석합니다. 실거래 또는 규제자본 산출이 아닙니다. 가격은 제3자 미러이며 가중치, 한도 및 시나리오는 가정입니다.

**AI-assisted independent portfolio work.** Scope, assumptions, data lineage, validation and limitations are disclosed; no production deployment or certification claimed.
