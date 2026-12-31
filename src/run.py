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
        if len(p)!=4280 or not -.35<dd<-.32: raise ValueError("Historical snapshot integrity check failed")
    f=forecasts(port,c["window"],c["ewma_lambda"],c["ewma_seed"],c["alpha_levels"])
    b=backtests(f,c["validation_start"],c["holdout_start"])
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
    fig,ax=plt.subplots(figsize=(10,3.5),layout="constrained")
    ax.plot(hold.target_date,hold.actual_loss*100,lw=.6,alpha=.65,label="Realized hypothetical portfolio loss",color="#728399")
    ax.plot(hold.target_date,hold["var"]*100,lw=1.1,label="Ex-ante 99% VaR",color="#166C85")
    hit=hold.actual_loss>hold["var"]
    ax.scatter(hold.loc[hit,"target_date"],hold.loc[hit,"actual_loss"]*100,color="#BB3E37",s=13,label="Breach",zorder=4)
    ax.set_ylabel("Loss / NAV (%)");ax.set_title("Holdout: daily 99% VaR versus realized loss")
    ax.axhline(0,color="#bcc4cc",lw=.6);ax.legend(loc="upper right",fontsize=8)
    fig.savefig(out/"holdout_var.svg");plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4),layout="constrained");st=baseline.sort_values("loss_with_exit_cost")
    ax.barh(st.scenario,st.loss_with_exit_cost*100,color=["#173F5F" if t=="historical" else "#D17B48" for t in st.kind])
    ax.axvline(lim["stress_loss_pct"]*100,color="#BB3E37",ls="--",label="Illustrative loss limit")
    ax.set_xlabel("Loss including hypothetical exit cost / NAV (%)");ax.legend(loc="lower right",fontsize=8)
    ax.set_title("Joint shock revaluation of static positions");fig.savefig(out/"stress.svg");plt.close(fig)
    # Write machine-readable provenance and a generated committee memo.
    summary={"data_kind":args.data_kind,"price_sha256":hashlib.sha256(args.prices.read_bytes()).hexdigest(),
             "first_price":str(p.index[0].date()),"last_price":str(p.index[-1].date()),"price_rows":len(p),"return_rows":len(r),
             "notional_usd":notional,"selected_model":selected,"validation_coverage_rule_pass":eligible,
             "annual_vol_500":float(normal),"adverse_correlation_vol":float(adverse),"worst_historical_10_sessions":rolling,
             "risk_breaches":gate.loc[gate.status=="BREACH","metric"].tolist(),"snapshot":cur}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    h=b[(b.period=="holdout")&np.isclose(b.alpha,.99)].copy()
    mt=pd.DataFrame({"Model":h.model,"n":h.n,"Breaches":h.breaches,"Expected":h.expected.round(2),"Exact coverage p":h.exact_binomial_p.round(3),"Independence p":h.christoffersen_ind_p.round(3),"Pinball (bp)":(h.pinball*1e4).round(3)})
    gt=pd.DataFrame({"Metric":gate.metric,"Actual":gate.value.map(pct),"Limit":gate.limit.map(pct),"Status":gate.status})
    st=pd.DataFrame({"Scenario":baseline.scenario,"Type":baseline.kind,"Net loss":baseline.loss_with_exit_cost.map(pct),"Loss USD":baseline.loss_usd.map(usd)})
    at=pd.DataFrame({"Case":alt.case,"99% VaR":alt.var99.map(pct),"97.5% ES":alt.es975.map(pct),"Worst stress":alt.worst_stress.map(pct)})
    worst_row=baseline.loc[baseline.loss_with_exit_cost.idxmax()]
    rev=(lim["stress_loss_pct"]-worst_row.assumed_exit_cost)/worst_row.market_loss if worst_row.market_loss>0 else float("nan")
    memo=f"""# Portfolio risk committee brief

**As of {summary['last_price']} | USD hypothetical reference portfolio | {args.data_kind.upper()}**  
NAV: {usd(notional)}. Asset-price observations are not realized returns of any actual account.

## Decision required
{len(summary['risk_breaches'])} of {len(gate)} illustrative controls breach. Escalate breaches to a simulated risk committee; verify positions, valuation and inputs before any risk decision. Compare a 10 percentage-point cash counterfactual without representing an approved trade. Selected model: **{selected}**, using 2018–2020 validation only. Validation coverage rule satisfied: **{eligible}**. If false, the score-based fallback is provisional and demands review regardless of holdout results.

{table(gt)}

## Model validation (2021–2024 only, 99% one-day)
{table(mt)}

Expected violations are n × 1%; an exact binomial test checks frequency, not clustering, and independence p-values are asymptotic. The conditional ES severity comparison in the CSV is descriptive, not a formal ES backtest. Low violation counts imply limited power. No test passing establishes model adequacy.

![Holdout VaR](holdout_var.svg)

## Joint stress losses
{table(st)}

![Stress losses](stress.svg)

Historical windows have different durations; these are revaluation episodes, not comparable daily VaR probabilities. Exit cost is a stipulated one-way full liquidation add-on, not observed market bid/ask or a liquidity model. The historical 10-session worst static-position loss is {pct(rolling['loss'])} ({rolling['start']} to {rolling['end']}), excluding exit cost. The stress loss limit applies to the listed scenarios, not every conceivable scenario.

## Risk concentrations and counterfactual
500-day annualized ex-post volatility: {pct(normal)}; hypothetical correlation blend toward +1 increases it to {pct(adverse)} with marginal variances unchanged. See signed Euler contributions in the CSV; diversification can produce negative contributions. Positive risk shares normalize positives only (not signed risk shares).

{table(at)}

The cash counterfactual shifts five percentage points from each equity ETF into zero-return USD cash. It omits cash carry, taxes, market impact and opportunity cost, and is not selected by performance optimization. If residual stress still breaches, repeat the risk review rather than declaring success. Holding the exit-cost add-on fixed, scaling the worst scenario's joint market shocks linearly to {rev:.2f}× reaches the illustrative limit; this is a reverse-stress heuristic, not scenario likelihood.

## Operational response
1. Same day: market risk analyst checks data quality, limit definitions and P&L reconciliation; notify desk and risk manager of breaches.
2. Next review: desk explains positions and proposes alternative hedges/reductions; treasury checks liquidity and funding; independent model validation checks calibration and clustering.
3. Risk committee decides on temporary limit exception or remediation deadline, tracks owner and recalculates all limits; no automated trading. Record scenario assumptions and approvals.

## Scope
Weights, NAV, limits, scenario shocks, exit costs and response owners are illustrative. Daily forecast losses use hypothetical daily target-weight rebalancing at constant notional; stress uses static endpoint positions, no rebalancing within event. No derivatives, leverage, margin, intraday liquidity, security-level rates/FX or actual booked positions. See README for price provenance and reproduction.
"""
    (out/"committee_brief.md").write_text(memo,encoding="utf-8")
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
