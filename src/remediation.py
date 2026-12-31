"""限额突破后的处置：要减多少仓才能达标，代价多大，限额和组合定位是否匹配。

所有方案只卖出现有持仓、换成美元现金，不买入其他资产来"凑"达标。
原因：如果允许加仓，求解器会大量买入美元ETF（情景里只有它上涨），那是在押注情景，不是降低风险。
"""
import numpy as np
import pandas as pd
from scipy.optimize import linprog


def shock_matrix(contrib, assets):
    return contrib.pivot(index="scenario", columns="asset", values="shock").reindex(columns=assets)


def losses(w, shocks, cost):
    """各情景损失（含假设的退出成本），占净值比例。"""
    return -(shocks @ w) + float((w * cost).sum())


def min_sale(w, shocks, cost, limit):
    """在每个情景都不超过限额的前提下，卖出金额最小的组合。返回新权重（含现金），做不到则返回None。"""
    a = w.index
    # 变量 = 保留的权重；目标 = 保留得最多
    res = linprog(-np.ones(len(a)), A_ub=(-shocks[a] + cost[a]).to_numpy(), b_ub=np.full(len(shocks), limit),
                  bounds=[(0, float(v)) for v in w], method="highs")
    if not res.success:
        return None
    keep = pd.Series(res.x, index=a)
    keep["CASH"] = 1 - keep.sum()
    return keep


def scale_down(w, shocks, cost, limit):
    """所有持仓按同一比例减少，直到最差情景等于限额。"""
    k = min(1.0, limit / float(losses(w, shocks, cost).max()))
    x = w * k
    x["CASH"] = 1 - x.sum()
    return x


def equity_hedge(w, shocks, cost, asset="SPY"):
    """保留全部持仓，用等额空头完全对冲某一资产（不计保证金、展期和基差）。"""
    return losses(w, shocks, cost) + w[asset] * shocks[asset]


def sale_order(w, shocks, cost, scenario):
    """在指定情景里，每卖出1美元能少亏多少。"""
    v = -(shocks.loc[scenario, w.index]) + cost[w.index]
    return pd.DataFrame({"asset": w.index, "weight": w.to_numpy(), "loss_saved_per_dollar": v.to_numpy(),
                         "max_loss_saved": (v * w).to_numpy()}).sort_values("loss_saved_per_dollar", ascending=False)
