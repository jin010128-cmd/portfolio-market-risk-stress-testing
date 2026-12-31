# 投资组合市场风险与压力测试

**一个1,000万美元的跨资产组合，风险超限了，该怎么处理？**
从每日风险计量、模型检验、压力测试，到算出要减多少仓、代价多大、限额是否合理。

[风险委员会简报](outputs/committee_brief.md) · [学习手册](docs/study_guide.md) · [面试复盘](docs/interview_cn.md) · [方法说明（英文）](docs/model_card.md) · [数据来源](data/README.md)

## 结论（截至2026-12-24）

| 问题 | 发现 |
|---|---|
| 现在超限了吗 | 是。99% VaR 2.73%（限额1.75%），97.5% ES 2.59%（限额2.25%），最差压力损失19.80%（限额8%） |
| 是模型太敏感吗 | 不像。采用的模型在没参与选择的2025–2026年仍然合格：预期突破5次，实际7次；另外两种方法各12次，不合格 |
| 是情景太极端吗 | 不是。5个历史情景里有4个超过8%。2026年8–11月，同样的持仓亏了约8.8%，黄金同期跌了约24% |
| 先减什么 | 新兴市场股票。清掉这15%后，VaR和ES回到限额内，但压力损失仍有14.83% |
| 要完全达标呢 | 至少卖出41.22%的净值，美股只剩约4%。完全对冲美股也不够，仍亏12.00% |
| 建议 | 先减新兴市场股票，并申请带期限的临时例外；再由委员会决定是保留8%限额，还是保留约45%股票的定位。两者不能同时成立 |

![每日VaR](outputs/holdout_var.svg)

## 做法
1. **计量：** 每天只用前一天为止的数据，比较历史模拟、EWMA正态和过滤历史模拟三种方法。
2. **检验：** 2018–2020年选模型，2021–2024年检验，2025–2026年再用新数据检验一次，参数不变。
3. **压力测试：** 5个历史情景加4个假设情景，对固定持仓重新估值。
4. **处置：** 用线性规划求出“在所有情景下都达标、卖出最少”的方案，与按比例减仓、对冲和原方案比较。
5. **限额检查：** 把限额放宽到10%、12%、15%、18%，看各需要减多少仓。

**为什么只允许卖出换成现金：** 如果允许加仓，求解器会大量买入美元，因为最差情景里只有美元上涨。但2025年关税冲击中美元和股票一起下跌，这样做是在押注情景，不是降低风险。

## 组合
美股SPY 30%、新兴市场EEM 15%、美国国债IEF 25%、高收益债HYG 15%、黄金GLD 10%、美元UUP 5%。

组合、限额、假设情景和退出成本都是示例，不是任何机构的真实数据或投资建议。

## 运行
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/data.py snapshot --output data/prices.local.csv
python src/run.py --prices data/prices.local.csv --data-kind historical-mirror --out outputs
python src/robustness.py --prices data/prices.local.csv --out outputs/parameter_sensitivity.csv
```
无法下载行情时，可以用模拟数据检查程序：`python src/data.py synthetic --output data/qa.csv`，再以 `--data-kind synthetic --out outputs/qa` 运行。模拟结果不能当作市场结论。

原始行情不随仓库发布，只发布汇总结果。

## English summary
Market-risk case on a hypothetical USD 10m six-ETF book (data to 24 Dec 2026). The pre-selected filtered historical simulation model remains acceptable on unused 2025–26 data (7 breaches vs 5.0 expected at 99%), while two alternatives fail. VaR, ES and stress limits are all breached. Selling emerging-market equity restores VaR and ES but not stress; meeting the 8% stress limit in every scenario needs selling at least 41% of NAV, so the limit and the 45% equity mandate are inconsistent. Limits, shocks and costs are illustrative.

## 한국어 요약
1,000만 달러 가상 포트폴리오의 VaR·ES 측정, 기간 외 검증, 스트레스 테스트와 한도 초과 대응을 다룬 개인 프로젝트입니다. 모든 시나리오에서 8% 한도를 지키려면 순자산의 최소 41%를 매도해야 하므로, 한도와 주식 45% 비중이 서로 맞지 않는다는 결론을 제시합니다. 한도와 충격, 비용은 가정입니다.

个人研究，使用AI辅助完成，不是实盘或监管资本测算。
