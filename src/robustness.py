"""Parameter robustness, not post-holdout tuning. Validation only + end-date snapshot."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from risk import load_prices,ewma_state,empirical_tail,backtest_one
ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--prices",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();c=json.loads((ROOT/"config/portfolio.json").read_text());w=pd.Series(c["weights"])
    p=load_prices(a.prices,w.index.tolist(),c["start"],c["end"])
    r=p.pct_change(fill_method=None).iloc[1:]@w;x=r.to_numpy()
    rows=[]
    for win,decay in [(250,.94),(500,.92),(500,.94),(500,.97),(750,.94)]:
        sig=ewma_state(x,decay,c["ewma_seed"]);z=np.full(len(x),np.nan)
        z[c["ewma_seed"]:]=-x[c["ewma_seed"]:]/sig[c["ewma_seed"]:len(x)]
        records=[]
        for i in np.where((r.index>=pd.Timestamp(c["validation_start"]))&(r.index<pd.Timestamp(c["holdout_start"])))[0]:
            if i<win+c["ewma_seed"]:continue
            v,e=empirical_tail(z[i-win:i],.99)
            records.append((r.index[i],-x[i],v*sig[i],e*sig[i],.99))
        g=pd.DataFrame(records,columns=["target_date","actual_loss","var","es","alpha"]);b=backtest_one(g)
        sv,se=empirical_tail(z[-win:],.99)
        v975,e975=empirical_tail(z[-win:],.975)
        rows.append(dict(window=win,decay=decay,predeclared_baseline=(win==500 and decay==.94),
                         validation_n=b["n"],validation_breaches=b["breaches"],validation_exact_p=b["exact_binomial_p"],
                         validation_independence_p=b["christoffersen_ind_p"],validation_pinball=b["pinball"],
                         snapshot_var99=sv*sig[-1],snapshot_es975=e975*sig[-1]))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out,index=False,float_format="%.9g")
if __name__=="__main__":main()
