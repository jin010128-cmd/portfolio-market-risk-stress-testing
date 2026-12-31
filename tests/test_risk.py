import sys, unittest
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from risk import empirical_tail, ewma_state, forecasts, backtest_one, choose_model, risk_contributions, stress_rows, load_prices, backtests
from remediation import losses, min_sale, scale_down, equity_hedge
class RiskTests(unittest.TestCase):
    def test_empirical_tail_fractional(self):
        # Worst 1.5 of 10 observations, not an average of all >= quantile ties.
        v,e=empirical_tail(np.arange(1,11),.85)
        self.assertAlmostEqual(v,9);self.assertAlmostEqual(e,(10+0.5*9)/1.5)
    def test_es_at_least_var_with_ties(self):
        v,e=empirical_tail([2,2,2,1,0],.8)
        self.assertGreaterEqual(e+1e-12,v)
    def test_ewma_lag(self):
        x=np.ones(100)*.01; a=ewma_state(x,.94,10)
        x[80]=.5;b=ewma_state(x,.94,10)
        np.testing.assert_allclose(a[:81],b[:81],equal_nan=True)
        self.assertGreater(b[81],a[81])
    def test_forecast_future_not_used(self):
        r=pd.Series(np.random.default_rng(2).normal(0,.01,100),index=pd.bdate_range("2020-01-01",periods=100))
        f=forecasts(r,30,.94,10,[.99])
        r.iloc[80:]*=10;g=forecasts(r,30,.94,10,[.99])
        mask=f.target_date<=r.index[80]
        np.testing.assert_allclose(f.loc[mask,["var","es"]],g.loc[mask,["var","es"]])
    def test_losses_not_negative_sign_flip(self):
        r=pd.Series([-0.01,0.01]*40,index=pd.bdate_range("2020-01-01",periods=80))
        f=forecasts(r,30,.94,10,[.95])
        self.assertTrue((f["var"]>0).all())
    def test_backtest_strict_breach(self):
        n=20;g=pd.DataFrame({"target_date":pd.bdate_range("2020-01-01",periods=n),"actual_loss":[.02,.01]+[0.]*(n-2),"var":.01,"es":.02,"alpha":.95})
        self.assertEqual(backtest_one(g)["breaches"],1)
    def test_no_breaches_boundary(self):
        g=pd.DataFrame({"target_date":pd.bdate_range("2020-01-01",periods=20),"actual_loss":0.,"var":.02,"es":.03,"alpha":.95})
        z=backtest_one(g);self.assertEqual(z["breaches"],0);self.assertTrue(np.isfinite(z["kupiec_p"]));self.assertTrue(np.isnan(z["christoffersen_ind_p"]))
    def test_selection_ignores_holdout(self):
        b=pd.DataFrame({"period":["validation","validation","holdout"],"model":["A","B","B"],"alpha":.99,"exact_binomial_p":[.6,.6,.6],"christoffersen_ind_p":[.6,.6,.6],"pinball":[.1,.2,-1.]})
        self.assertEqual(choose_model(b),("A",True))
    def test_euler_adds_up(self):
        r=pd.DataFrame(np.random.default_rng(4).normal(size=(100,3)),columns=list("ABC"))
        w=np.array([.3,.3,.4]);rc=risk_contributions(r,w)
        self.assertAlmostEqual(rc.signed_vol_share.sum(),1)
        self.assertAlmostEqual(rc.annual_vol_contribution.sum(),np.sqrt(w@r.cov().to_numpy()@w*252))
    def test_stress_revaluation(self):
        p=pd.DataFrame({"A":[100,80],"B":[100,110]},index=pd.to_datetime(["2020-01-01","2020-01-03"]))
        w={"A":.6,"B":.4};s={"historical":[{"name":"X","start":"2020-01-01","end":"2020-01-03"}],"hypothetical":[]}
        out,c=stress_rows(p,w,s,{"A":10,"B":20})
        self.assertAlmostEqual(out.market_loss.iloc[0],.08)
        self.assertAlmostEqual(c.loss.sum(),.08)
        self.assertAlmostEqual(out.loss_with_exit_cost.iloc[0],.0814)
    def test_invalid_missing_price(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.csv";p.write_text("Date,A\n2020-01-01,2\n2020-01-02,\n")
            with self.assertRaises(ValueError):load_prices(p,["A"])
    def test_nonmonotonic_prices(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.csv";p.write_text("Date,A\n2020-01-02,2\n2020-01-01,3\n")
            with self.assertRaises(ValueError):load_prices(p,["A"])

class RemediationTests(unittest.TestCase):
    def setUp(self):
        self.w=pd.Series({"A":.6,"B":.4}); self.c=pd.Series({"A":.001,"B":.002})
        self.s=pd.DataFrame({"A":[-.3,-.1],"B":[-.1,-.2]},index=["x","y"])
    def test_min_sale_meets_limit_and_never_buys(self):
        x=min_sale(self.w,self.s,self.c,.08)
        self.assertLessEqual(losses(x[["A","B"]],self.s,self.c).max(),.08+1e-9)
        self.assertTrue((x[["A","B"]]<=self.w+1e-12).all()); self.assertAlmostEqual(x.sum(),1)
    def test_min_sale_is_not_worse_than_scaling(self):
        self.assertLessEqual(min_sale(self.w,self.s,self.c,.08)["CASH"],scale_down(self.w,self.s,self.c,.08)["CASH"]+1e-12)
    def test_no_sale_when_already_inside_limit(self):
        self.assertAlmostEqual(min_sale(self.w,self.s,self.c,.5)["CASH"],0)
    def test_full_hedge_removes_only_that_asset(self):
        np.testing.assert_allclose(equity_hedge(self.w,self.s,self.c,"A"),-(self.s.B*.4)+.6*.001+.4*.002)
    def test_fresh_period_is_separate(self):
        d=pd.bdate_range("2024-12-02",periods=60)
        f=pd.DataFrame({"target_date":d,"model":"A","alpha":.95,"actual_loss":0.,"var":.02,"es":.03})
        b=backtests(f,"2018-01-01","2021-01-01","2025-01-01").set_index("period")
        self.assertEqual(b.n["holdout"]+b.n["fresh"],60); self.assertEqual(b.n["holdout"],int((d<"2025-01-01").sum()))
if __name__=="__main__":unittest.main()
