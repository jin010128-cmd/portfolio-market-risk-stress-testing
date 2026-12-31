"""Reproduce the evidence pack with no investment-management claim."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from risk import load_prices, forecasts, backtests, choose_model, risk_contributions, stress_rows, MODELS, empirical_tail, ewma_state
from scipy.stats import norm
from remediation import shock_matrix, losses, min_sale, scale_down, equity_hedge, sale_order

NAMES={"SPY":"美股","EEM":"新兴市场股票","IEF":"美国国债","HYG":"高收益债","GLD":"黄金","UUP":"美元","CASH":"现金"}
MODEL_CN={"Historical":"历史模拟","EWMA Gaussian":"EWMA正态","Filtered historical":"过滤历史模拟"}
SCENARIO_CN={"GFC repricing":"2008年金融危机","COVID-19 liquidation":"2020年疫情抛售","2022 inflation / rate shock":"2022年通胀加息","2025 tariff shock":"2025年关税冲击","2026 autumn EM and gold drawdown":"2026年秋季新兴市场和黄金下跌","Equity crash / flight to quality":"股市大跌、资金避险","Rates +200bp / spread +200bp":"利率和信用利差各升200基点","USD surge / EM risk-off":"美元走强、新兴市场下跌","Joint drawdown / diversification breakdown":"股债金同跌、分散失效"}

ROOT=Path(__file__).resolve().parents[1]

def save(df,path):
    df.to_csv(path,index=False,float_format="%.9g")

def table(df):
    """Basic markdown without tabulate dependency."""
    cols=list(df.columns)
    return "| "+" | ".join(cols)+" |\n| "+" | ".join(["---"]*len(cols))+" |\n"+"\n".join("| "+" | ".join(str(v).replace("|","/") for v in row)+" |" for row in df.itertuples(index=False,name=None))

def snap_for(r,c,model):
    x=r.to_numpy(); s=ewma_state(x,c["ewma_lambda"],c["ewma_seed"])
    win=c["window"]; j=len(x)
    vals={}
    for a in c["alpha_levels"]:
        if model=="Historical": var,es=empirical_tail(-x[-win:],a)
        elif model=="EWMA Gaussian":
            z=norm.ppf(a);var,es=z*s[j],norm.pdf(z)/(1-a)*s[j]
        else:
            var,es=empirical_tail(-x[-win:]/s[j-win:j],a)
            var,es=var*s[j],es*s[j]
        vals[a]=(float(var),float(es))
    return vals

def pct(x):return f"{100*x:.2f}%"
def usd(x):return f"${x:,.0f}"
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--prices",required=True,type=Path)
    ap.add_argument("--data-kind",required=True,choices=["historical-mirror","synthetic"])
    ap.add_argument("--out",type=Path,default=ROOT/"outputs")
    args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    (out/"full").mkdir(exist_ok=True)
    c=json.loads((ROOT/"config/portfolio.json").read_text())
    sc=json.loads((ROOT/"config/stress.json").read_text())
    w=pd.Series(c["weights"],dtype=float); notional=c["notional_usd"]
    assert np.isclose(w.sum(),1) and (w>=0).all()
    p=load_prices(args.prices,w.index.tolist(),c["start"],c["end"])
    if p.index[0]!=pd.Timestamp(c["start"]) or p.index[-1]!=pd.Timestamp(c["end"]): raise ValueError("Date coverage not exact")
    r=p.pct_change(fill_method=None).iloc[1:]; port=r@w
    if args.data_kind=="historical-mirror":
        # Data sanity check against broad, well-known SPY COVID decline (not source authentication).
        dd=p.loc["2020-03-23","SPY"]/p.loc["2020-02-19","SPY"]-1
        if len(p)!=4777 or not -.35<dd<-.32: raise ValueError("Historical snapshot integrity check failed")
    f=forecasts(port,c["window"],c["ewma_lambda"],c["ewma_seed"],c["alpha_levels"])
    b=backtests(f,c["validation_start"],c["holdout_start"],c["fresh_start"])
    selected,eligible=choose_model(b)
    save(b,out/"model_backtests.csv")
    save(f,out/"full"/"daily_forecasts.local.csv")
    latest=f[f.target_date.isna()].copy()
    latest["var_usd"]=latest["var"]*notional;latest["es_usd"]=latest.es*notional
    save(latest.drop(columns=["target_date","actual_loss"]),out/"latest_forecasts.csv")
    rc=risk_contributions(r.tail(c["window"]),w)
    save(rc,out/"risk_contributions.csv")
    corr=r.tail(c["window"]).corr();corr.to_csv(out/"correlation.csv",float_format="%.6f")
    # Separately assess "diversification breakdown": hypothetical positive correlation convergence across the portfolio.
    # Blend original corr with all-ones PSD correlation at 50%; no estimated future correlation claim.
    vol=r.tail(c["window"]).std().to_numpy()*np.sqrt(252); mat=corr.to_numpy()
    x=w.to_numpy()
    normal=np.sqrt(x@(np.outer(vol,vol)*mat)@x)
    adverse=np.sqrt(x@(np.outer(vol,vol)*(.5*mat+.5*np.ones_like(mat)))@x)
    baseline,contrib=stress_rows(p,w,sc,c["exit_cost_bps"])
    baseline["loss_usd"]=baseline.loss_with_exit_cost*notional
    save(baseline,out/"stress_results.csv")
    save(contrib,out/"stress_contributions.csv")
    # Ex post scan of ALL trailing 10-session static-weights repricings; no future use in daily forecast.
    roll=(p/p.shift(10)-1)@w; worst=roll.idxmin()
    rolling={"start":str(p.index[p.index.get_loc(worst)-10].date()),"end":str(worst.date()),"loss":float(-roll.loc[worst])}
    # Same model and positions at snapshot for counterfactual risk remediation; not optimized or actual trades.
    candidate=w.copy();candidate.loc["CASH"]=0.
    for k,d in c["candidate_cash_shift"].items():candidate.loc[k]+=d
    assert np.isclose(candidate.sum(),1) and (candidate>=0).all()
    p2=p.assign(CASH=1.0);r2=r.assign(CASH=0.)
    alternatives=[]
    for name,pr,ret,weights in [("Baseline",p,r,w),("10% cash counterfactual",p2,r2,candidate)]:
        s=snap_for(ret@weights,c,selected)
        st,_=stress_rows(pr,weights,sc,c["exit_cost_bps"])
        alternatives.append(dict(case=name,var99=s[.99][0],es975=s[.975][1],
                                worst_stress=float(st.loss_with_exit_cost.max()),worst_scenario=st.loc[st.loss_with_exit_cost.idxmax(),"scenario"],
                                historical_assumed_exit_cost=float(st.assumed_exit_cost.iloc[0])))
    alt=pd.DataFrame(alternatives);save(alt,out/"mitigation_comparison.csv")
    cur=alternatives[0];lim=c["limits"]
    # ---------- 处置方案：先算要减多少，再算代价 ----------
    cost=pd.Series(c["exit_cost_bps"],dtype=float)/1e4; shocks=shock_matrix(contrib,w.index); L=lim["stress_loss_pct"]
    hist=[s["name"] for s in sc["historical"]]; full=r.assign(CASH=0.)
    worst_name=losses(w,shocks,cost).idxmax()
    def case(name,x):
        x=x.reindex([*w.index,"CASH"]).fillna(0.); l=losses(x[w.index],shocks,cost); pr=full@x; s=snap_for(pr,c,selected)
        return dict(case=name,sold=float(x["CASH"]),worst_stress=float(l.max()),worst_historical=float(l[hist].max()),scenarios_over_limit=int((l>L+1e-9).sum()),
                    var99=s[.99][0],es975=s[.975][1],hist_vol=float(pr.std()*252**.5),
                    hist_return_ex_cash_interest=float(pr.mean()*252),trade_cost_usd=float(((w-x[w.index]).clip(lower=0)*cost[w.index]).sum()*notional),**{f"w_{a}":float(x[a]) for a in x.index})
    ls=min_sale(w,shocks,cost,L); plans=[case("现状",w.copy()),case("原方案：股票减10个百分点",candidate),case("最少卖出达标",ls),case("全部按比例减仓",scale_down(w,shocks,cost,L)),case("只要求历史情景达标",min_sale(w,shocks.loc[hist],cost,L))]
    first=w.copy();first["EEM"]=0.;first["CASH"]=w["EEM"];plans.insert(2,case("第一步：清掉新兴市场股票",first))
    rem=pd.DataFrame(plans);save(rem,out/"remediation.csv")
    grid=pd.DataFrame([dict(limit=g,**{k:v for k,v in case("",min_sale(w,shocks,cost,g)).items() if k in("sold","hist_vol","var99","worst_historical","w_SPY","w_EEM")}) for g in c["limit_grid"]]);save(grid,out/"limit_frontier.csv")
    hedge=float(equity_hedge(w,shocks,cost).max()); order=sale_order(w,shocks,cost,worst_name);save(order,out/"sale_order.csv")
    gates=[("1-day 99% VaR",cur["var99"],lim["var99_pct"],"Risk analytics","Verify data and model; desk explain exposure; escalate to risk committee"),
           ("1-day 97.5% ES",cur["es975"],lim["es975_pct"],"Risk analytics","Review fat-tail exposures/limits and correlated risk"),
           ("Worst listed stress incl. exit cost",cur["worst_stress"],lim["stress_loss_pct"],"Portfolio risk","Request exposure reduction/hedge alternatives; validate execution costs"),
           ("Largest positive vol contribution share",float(rc.positive_contribution_share.max()),lim["positive_risk_contribution_share"],"Portfolio risk","Review concentration by desk and asset; no forced trade without authorization")]
    gate=pd.DataFrame([dict(metric=metric,value=value,limit=limit,status="BREACH" if value>limit else "PASS",owner=owner,response=action)
                       for metric,value,limit,owner,action in gates])
    save(gate,out/"risk_limits.csv")
    # Plot aggregate risk forecast and loss series for the OOS window; image contains no raw prices.
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":110})
    hold=f[(f.model==selected)&np.isclose(f.alpha,.99)&(f.target_date>=pd.Timestamp(c["holdout_start"]))]
    plt.rcParams["font.sans-serif"]=["Noto Sans CJK SC","Noto Sans CJK JP","Noto Sans CJK KR","Microsoft YaHei","PingFang SC","DejaVu Sans"];plt.rcParams["axes.unicode_minus"]=False
    fig,ax=plt.subplots(figsize=(10,3.5),layout="constrained")
    ax.plot(hold.target_date,hold.actual_loss*100,lw=.6,alpha=.65,label="组合每日损失（负数为盈利）",color="#728399")
    ax.plot(hold.target_date,hold["var"]*100,lw=1.1,label="前一日预测的99% VaR",color="#166C85")
    hit=hold.actual_loss>hold["var"]
    ax.scatter(hold.loc[hit,"target_date"],hold.loc[hit,"actual_loss"]*100,color="#BB3E37",s=13,label="突破",zorder=4)
    ax.set_ylabel("损失占净值（%）");ax.set_title("2021–2026年：每日99% VaR与实际损失")
    ax.axvline(pd.Timestamp(c["fresh_start"]),color="#172b3a",ls=":",lw=1);ax.text(pd.Timestamp(c["fresh_start"]),ax.get_ylim()[1]*.92," 旧版定稿时没用过的数据",fontsize=8);ax.axhline(0,color="#bcc4cc",lw=.6);ax.legend(loc="lower left",fontsize=8,ncol=3)
    fig.savefig(out/"holdout_var.svg");plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4),layout="constrained");st=baseline.sort_values("loss_with_exit_cost")
    ax.barh(st.scenario.map(SCENARIO_CN),st.loss_with_exit_cost*100,color=["#173F5F" if t=="historical" else "#D17B48" for t in st.kind])
    ax.axvline(lim["stress_loss_pct"]*100,color="#BB3E37",ls="--",label="示例限额 8%")
    ax.set_xlabel("损失占净值（%），含假设的退出成本");ax.legend(loc="lower right",fontsize=8)
    ax.set_title("各压力情景下的损失（蓝色为历史，橙色为假设）");fig.savefig(out/"stress.svg");plt.close(fig)
    # Write machine-readable provenance and a generated committee memo.
    summary={"data_kind":args.data_kind,"price_sha256":hashlib.sha256(args.prices.read_bytes()).hexdigest(),
             "first_price":str(p.index[0].date()),"last_price":str(p.index[-1].date()),"price_rows":len(p),"return_rows":len(r),
             "notional_usd":notional,"selected_model":selected,"validation_coverage_rule_pass":eligible,
             "annual_vol_500":float(normal),"adverse_correlation_vol":float(adverse),"worst_historical_10_sessions":rolling,
             "risk_breaches":gate.loc[gate.status=="BREACH","metric"].tolist(),"snapshot":cur,"spy_fully_hedged_worst_stress":hedge}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    def bt(period,a=.99):
        h=b[(b.period==period)&np.isclose(b.alpha,a)].set_index("model"); return h
    H,N=bt("holdout"),bt("fresh")
    mt=pd.DataFrame([{"方法":MODEL_CN[m]+("（采用）" if m==selected else ""),"2021–2024年 突破/预期":f"{H.breaches[m]} / {H.expected[m]:.1f}","p值":f"{H.exact_binomial_p[m]:.3f}","2025–2026年 突破/预期":f"{N.breaches[m]} / {N.expected[m]:.1f}","p值 ":f"{N.exact_binomial_p[m]:.3f}","新数据是否合格":"合格" if N.exact_binomial_p[m]>=.05 else "不合格"} for m in MODELS])
    metric_cn=dict(zip(gate.metric,["1日99% VaR","1日97.5% ES","最差压力损失（含退出成本）","最大单一资产的风险贡献"]))
    gt=pd.DataFrame({"指标":gate.metric.map(metric_cn),"当前":gate.value.map(pct),"示例限额":gate.limit.map(pct),"结果":gate.status.map({"BREACH":"**超限**","PASS":"通过"})})
    st=pd.DataFrame({"情景":baseline.scenario.map(SCENARIO_CN),"类型":baseline.kind.map({"historical":"历史","hypothetical":"假设"}),"起止":[f"{a} 至 {z}" if a else "—" for a,z in zip(baseline.start,baseline.end)],"损失":baseline.loss_with_exit_cost.map(pct),"金额":baseline.loss_usd.map(usd),"超过8%":np.where(baseline.loss_with_exit_cost>L,"是","否")})
    rt=pd.DataFrame({"方案":rem["case"],"卖出占净值":rem.sold.map(pct),"最差压力损失":rem.worst_stress.map(pct),"仍超限的情景":rem.scenarios_over_limit,"99% VaR":rem.var99.map(pct),"历史波动率":rem.hist_vol.map(pct),"历史年化收益（现金按0计）":rem.hist_return_ex_cash_interest.map(pct),"交易成本":rem.trade_cost_usd.map(usd)})
    lt=pd.DataFrame({"压力限额":grid.limit.map(lambda v:f"{v:.0%}"),"至少要卖出":grid.sold.map(pct),"美股剩余":grid.w_SPY.map(pct),"新兴市场剩余":grid.w_EEM.map(pct),"历史波动率":grid.hist_vol.map(pct)})
    ot=pd.DataFrame({"资产":order.asset.map(NAMES),"当前权重":order.weight.map(pct),"每卖1美元少亏":order.loss_saved_per_dollar.map(lambda v:f"{v:.2f}美元"),"全部卖出最多少亏":order.max_loss_saved.map(pct)})
    P=rem.set_index("case"); over=int((baseline.loss_with_exit_cost>L).sum()); over_h=int((baseline[baseline.kind=="historical"].loss_with_exit_cost>L).sum()); nh=len(hist)
    a26=contrib[contrib.scenario=="2026 autumn EM and gold drawdown"].set_index("asset").shock; l26=baseline.set_index("scenario").market_loss["2026 autumn EM and gold drawdown"]
    daily=[m for m in summary["risk_breaches"] if m.startswith("1-day")]; F=P.loc["第一步：清掉新兴市场股票"]
    head=(f"日常风险和压力损失都超限：99% VaR为 {pct(cur['var99'])}（限额 {pct(lim['var99_pct'])}），最差压力损失为 {pct(cur['worst_stress'])}（限额 {pct(L)}）。" if daily
          else f"日常风险指标通过，但压力损失超限：最差情景亏损 {pct(cur['worst_stress'])}，限额是 {pct(L)}。" if cur["worst_stress"]>L else "全部指标在限额以内。")
    fixed="日常指标可以回到限额以内" if F.var99<=lim["var99_pct"] and F.es975<=lim["es975_pct"] else "日常指标仍有超限"
    old="持仓没有变化。2024年底的99% VaR是1.26%、97.5% ES是1.31%，当时都通过；近期市场波动变大，同样的持仓现在超限。" if args.data_kind=="historical-mirror" else ""
    memo=f"""# 风险委员会简报

截至 {summary['last_price']} ｜ 1,000万美元模拟组合 ｜ 数据类型：{args.data_kind}

## 请委员会决定
**{head}**
{old}

建议：
1. **不直接豁免。** {len(baseline)}个情景中有{over}个超限，其中{nh}个历史情景里有{over_h}个。这不是单个极端假设造成的。
2. **先卖出新兴市场股票。** 它每卖1美元减少的压力损失最多。做完后99% VaR降到 {pct(F.var99)}、97.5% ES降到 {pct(F.es975)}，{fixed}；最差压力损失降到 {pct(F.worst_stress)}，仍超限，需要带期限的临时例外。
3. **再二选一。** 保留8%的限额，就至少卖出 {pct(P.sold['最少卖出达标'])} 的净值；保留现在的股债配置，就要由委员会正式把压力限额改到与之匹配的水平，不能靠反复豁免。

{table(gt)}

## 1. 日常模型还可靠吗
{table(mt)}

采用的模型在2018–2020年选定（验证期规则通过：{"是" if eligible else "否"}），之后没有调整。2025–2026年是旧版定稿时没有使用过的数据。突破次数很少，检验能力有限；合格只表示没有发现明显问题，不证明模型正确。

![每日VaR](holdout_var.svg)

## 2. 压力损失从哪里来
{table(st)}

**2026年的例子说明分散可能失效。** 8月27日至11月20日，黄金ETF变动 {pct(a26['GLD'])}，新兴市场股票ETF变动 {pct(a26['EEM'])}，组合按固定持仓亏损 {pct(l26)}。黄金没有起到保护作用。

![压力损失](stress.svg)

历史情景长度不同，不能和单日VaR比较概率。两个假设情景（股市大跌、利率和利差上升）的总损失恰好相同，但亏损来源不同，见 `stress_contributions.csv`。

## 3. 减多少才够
{table(rt)}

只用股指空头完全对冲美股，最差损失仍有 {pct(hedge)}，因为国债、高收益债、新兴市场和黄金也在同时下跌。

最差情景里各资产的减仓效率：

{table(ot)}

**为什么不用优化器加仓美元来达标：** 情景里只有美元上涨，优化结果会大量买入美元。可是2025年关税冲击中美元和股票一起下跌，这种做法是在押注情景。因此所有方案只允许卖出换成现金。

## 4. 8%的限额合理吗
{table(lt)}

限额越低，剩下的股票越少。8%和“约45%股票”的组合定位互相矛盾，委员会应先明确更看重哪一个。

## 5. 执行分工
| 时间 | 事项 | 负责 |
| --- | --- | --- |
| 当天 | 核对持仓、价格和情景；通知投资经理和风险负责人 | 市场风险分析 |
| 3个交易日内 | 提交减仓或对冲方案，核实真实买卖价差和税费 | 投资经理、交易 |
| 5个交易日内 | 决定临时例外的上限和到期日，或批准减仓 | 风险委员会 |
| 每次调整后 | 重算全部限额；仍超限就继续上报 | 市场风险分析 |

## 局限
组合、限额、假设情景、退出成本、负责人和时限都是示例。历史收益来自2008–2026年的回溯计算，不是预测，现金利息没有计入，所以减仓的收益代价被高估。没有衍生品、杠杆、盘中流动性和真实盈亏数据。价格来自第三方镜像，见 `data/README.md`。
"""
    (out/"committee_brief.md").write_text(memo,encoding="utf-8")
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
