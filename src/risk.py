"""Market risk primitives. All losses are positive for adverse returns; units are decimal NAV."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from scipy.stats import norm, chi2, binomtest

MODELS = ("Historical", "EWMA Gaussian", "Filtered historical")

def load_prices(path, tickers, start=None, end=None):
    p = pd.read_csv(path, index_col="Date", parse_dates=True)
    if p.index.hasnans or p.index.has_duplicates or not p.index.is_monotonic_increasing:
        raise ValueError("Duplicate or non-increasing dates")
    p = p.loc[start:end, tickers].apply(pd.to_numeric, errors="raise")
    if len(p) < 2 or p.isna().any().any() or not np.isfinite(p.to_numpy()).all() or (p <= 0).any().any():
        raise ValueError("Missing, non-finite or non-positive price; no silent fill")
    return p

def empirical_tail(losses, alpha):
    """Inverted-CDF VaR and exact fractional worst-tail ES (including ties)."""
    x = np.sort(np.asarray(losses, dtype=float))[::-1]
    if not len(x) or not 0 < alpha < 1 or not np.isfinite(x).all():
        raise ValueError("Invalid losses or confidence")
    mass = (1-alpha)*len(x)
    n = min(len(x), int(np.floor(mass + 1e-10)))
    fraction = max(0.0, mass-n)
    es = (x[:n].sum() + (fraction*x[n] if n<len(x) else 0.0))/mass
    var = np.quantile(x, alpha, method="inverted_cdf")
    return float(var), float(es)

def ewma_state(r, decay, seed):
    """Forecast variance at t uses returns through t-1 only, seed first 60 past returns."""
    x = np.asarray(r, dtype=float)
    if len(x) <= seed or not 0 < decay < 1:
        raise ValueError("Invalid EWMA configuration")
    v = np.full(len(x)+1, np.nan)
    v[seed] = np.mean(x[:seed]**2)
    for i in range(seed, len(x)):
        v[i+1] = decay*v[i] + (1-decay)*x[i]**2
    return np.sqrt(np.maximum(v, 1e-16))

def forecasts(r, window, decay, seed, alphas):
    """Hold the hypothetical target allocation constant; each t forecast is ex ante."""
    x = r.to_numpy(dtype=float)
    s = ewma_state(x, decay, seed)
    z = np.full(len(x), np.nan)
    z[seed:] = -x[seed:] / s[seed:len(x)]
    rows = []
    for i in range(seed+window, len(x)+1):
        date = r.index[i] if i<len(x) else pd.NaT
        asof = r.index[i-1]
        actual = -x[i] if i<len(x) else np.nan
        for a in alphas:
            h = empirical_tail(-x[i-window:i], a)
            g = (float(norm.ppf(a)*s[i]), float(norm.pdf(norm.ppf(a))/(1-a)*s[i]))
            f = tuple(v*s[i] for v in empirical_tail(z[i-window:i], a))
            for name,(var,es) in zip(MODELS,(h,g,f)):
                rows.append((date,asof,name,a,actual,var,es))
    return pd.DataFrame(rows,columns=["target_date","as_of","model","alpha","actual_loss","var","es"])

def _ll(n1,n0,p):
    """Binomial log likelihood allowing boundary MLEs (0 log 0 := 0)."""
    if (p == 0 and n1) or (p == 1 and n0): return -np.inf
    return (n1*math.log(p) if n1 else 0.0)+(n0*math.log1p(-p) if n0 else 0.0)

def backtest_one(g):
    g=g.sort_values("target_date")
    y=g.actual_loss.to_numpy(); q=g["var"].to_numpy(); e=g.es.to_numpy()
    a=float(g.alpha.iloc[0]); n=len(y); p=1-a
    hits=(y>q).astype(int)
    k=int(hits.sum())
    lr_uc=max(0.,2*(_ll(k,n-k,k/n)-_ll(k,n-k,p)))
    p_uc=float(chi2.sf(lr_uc,1))
    t={f"n{i}{j}":int(np.sum((hits[:-1]==i)&(hits[1:]==j))) for i in (0,1) for j in (0,1)}
    n00,n01,n10,n11=(t[k] for k in ("n00","n01","n10","n11"))
    # Independence asymptotics are unreliable with very few violations; flag this, never declare proof.
    if n00+n01 and n10+n11:
        common=(n01+n11)/(n-1)
        ll_ind=_ll(n01,n00,n01/(n00+n01))+_ll(n11,n10,n11/(n10+n11))
        lr_ind=max(0.,2*(ll_ind-_ll(n01+n11,n00+n10,common)))
        p_ind=float(chi2.sf(lr_ind,1)); p_cc=float(chi2.sf(lr_uc+lr_ind,2))
    else: p_ind=p_cc=float("nan")
    exact=float(binomtest(k,n,p).pvalue)
    pinball=float(np.mean((a-(y<q).astype(float))*(y-q)))
    return dict(n=n,breaches=k,expected=n*p,breach_rate=k/n,kupiec_p=p_uc,exact_binomial_p=exact,
                christoffersen_ind_p=p_ind,conditional_coverage_p=p_cc,**t,pinball=pinball,
                mean_var=float(q.mean()),mean_es=float(e.mean()),
                realized_mean_breach_loss=float(y[hits==1].mean()) if k else np.nan,
                expected_es_on_breaches=float(e[hits==1].mean()) if k else np.nan,
                sparse_transitions=bool(k<10 or min(n01+n11,n10+n11)<10))

def backtests(f, validation_start, holdout_start, fresh_start=None):
    f=f.dropna(subset=["target_date"]).copy()
    f["period"]=np.where(f.target_date>=pd.Timestamp(holdout_start),"holdout",
                          np.where(f.target_date>=pd.Timestamp(validation_start),"validation","development"))
    if fresh_start: f.loc[f.target_date>=pd.Timestamp(fresh_start),"period"]="fresh"
    rows=[]
    for (period,model,alpha),g in f.groupby(["period","model","alpha"],sort=True):
        rows.append(dict(period=period,model=model,alpha=alpha,**backtest_one(g)))
    return pd.DataFrame(rows)

def choose_model(b):
    """Predeclared 99% validation-only rule; diagnostics, not proof of model correctness."""
    v=b[(b.period=="validation") & (np.isclose(b.alpha,.99))].copy()
    # Require coverage and clustering p-values >= 5%; exact is especially useful with sparse violations.
    eligible=v[(v.exact_binomial_p>=.05)&(v.christoffersen_ind_p>=.05)]
    pool=eligible if len(eligible) else v
    return str(pool.sort_values(["pinball","model"]).iloc[0].model), bool(len(eligible))

def risk_contributions(returns, w):
    """Euler decomposition of annualized volatility; signed contributions sum to total."""
    cov=returns.cov().to_numpy()*252
    x=np.asarray(w,dtype=float); vol=float(np.sqrt(x@cov@x))
    if vol<=0: raise ValueError("Degenerate covariance")
    rc=x*(cov@x)/vol
    positive=rc.clip(min=0)
    return pd.DataFrame({"asset":returns.columns,"weight":x,"annual_vol_contribution":rc,
                         "signed_vol_share":rc/vol,"positive_contribution_share":positive/positive.sum()})

def stress_rows(p, w, scenarios, exit_bps):
    """Static end-date positions are revalued using joint shocks, not a dynamic strategy."""
    result=[]; contributions=[]
    x=pd.Series(w,dtype=float).reindex(p.columns,fill_value=0)
    cost=sum(float(x.get(a,0))*float(exit_bps.get(a,0))/10000 for a in x.index)
    for s in scenarios["historical"]:
        start,end=pd.Timestamp(s["start"]),pd.Timestamp(s["end"])
        if start not in p.index or end not in p.index: raise ValueError(f"Missing stress date {s['name']}")
        shocks=p.loc[end]/p.loc[start]-1
        result.append((s["name"],"historical",str(start.date()),str(end.date()),shocks, cost))
    for s in scenarios["hypothetical"]:
        shocks=pd.Series(s["shocks"],dtype=float).reindex(p.columns)
        if "CASH" in p.columns: shocks.loc["CASH"]=0.
        if shocks.isna().any(): raise ValueError("Missing hypothetical shock")
        result.append((s["name"],"hypothetical","","",shocks, cost))
    rows=[]
    for name,kind,start,end,shocks,fee in result:
        loss=-x*shocks
        rows.append(dict(scenario=name,kind=kind,start=start,end=end,market_loss=float(loss.sum()),
                         assumed_exit_cost=fee,loss_with_exit_cost=float(loss.sum()+fee)))
        for asset,value in loss.items():
            contributions.append(dict(scenario=name,asset=asset,shock=float(shocks[asset]),loss=float(value)))
    return pd.DataFrame(rows),pd.DataFrame(contributions)
