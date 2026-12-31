"""Freeze the third-party adjusted-price snapshot or generate an explicitly synthetic QA fixture."""
import argparse
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

PINNED="https://raw.githubusercontent.com/manisahni/marketdata/b975236072a8f831a57c581ecffa725669838b05/daily_adjclose.csv"
SYMS=["SPY","EEM","IEF","HYG","GLD","UUP"]
def snapshot(output):
    p=pd.read_csv(PINNED,usecols=["Date",*SYMS],parse_dates=["Date"]).set_index("Date")
    p=p.loc["2007-12-31":"2026-12-24",SYMS]
    if len(p)!=4777 or p.isna().any().any(): raise ValueError("Pinned snapshot differs or is incomplete")
    p.to_csv(output,float_format="%.6f",index_label="Date",date_format="%Y-%m-%d")
    print("SHA256",hashlib.sha256(Path(output).read_bytes()).hexdigest())

def synthetic(output):
    # Data for software tests only; not market evidence. Reproducible correlated fat-tail shocks.
    rng=np.random.default_rng(202712)
    dates=pd.bdate_range("2007-12-31","2026-12-24")
    a=rng.standard_t(7,size=(len(dates),3))*.008
    b=np.array([[1,.1,.1],[1.2,.1,-.2],[-.22,.7,0],[.65,.3,-.1],[0,.2,.8],[-.1,-.13,-.3]])
    r=a@b.T+rng.normal(0,.0015,size=(len(dates),6))
    r[0]=0
    p=pd.DataFrame(100*np.cumprod(1+r,axis=0),index=dates,columns=SYMS)
    p.to_csv(output,float_format="%.6f",index_label="Date")
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("mode",choices=["snapshot","synthetic"]);ap.add_argument("--output",required=True)
    args=ap.parse_args();Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    (snapshot if args.mode=="snapshot" else synthetic)(args.output)
