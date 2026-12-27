"""Triple-difference model for the 2016 change in the motorcycle licensing age (17 to 16 years).

Unit: month x age (14, 15, 16 years) x road-user mode. Poisson model with all 2-way fixed effects; Driscoll-Kraay standard
errors with 12 lags."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

YASLAR = [14, 15, 16]
MODLAR = ["moto_surucu", "yaya", "bisiklet_surucu", "yolcu"]
FE = "C(yas):C(mod) + C(mod):C(ay_donem) + C(yas):C(ay_donem)"


def panel(k, bas, son):
    """Monthly counts by age and mode, with empty cells set to 0."""
    k = k[k.ay_donem.between(bas, son)]
    p = (k.groupby(["ay_donem", "yas", "mod"]).size()
         .reindex(pd.MultiIndex.from_product([sorted(k.ay_donem.unique()), YASLAR, MODLAR],
                                             names=["ay_donem", "yas", "mod"]), fill_value=0)
         .rename("n").reset_index())
    p["yas"] = p.yas.astype(int)
    p["t_idx"] = pd.PeriodIndex(p.ay_donem, freq="M").astype(int)
    p["t_idx"] = p.t_idx - p.t_idx.min()
    return p


def fit(p, terim, aile=sm.families.Poisson()):
    """Poisson (or other family) model with 2-way fixed effects."""
    m = smf.glm(f"n ~ {FE} + {terim}", p, family=aile)
    r = m.fit(cov_type="hac-groupsum", cov_kwds={"time": p.t_idx.to_numpy(), "maxlags": 12})
    return r


def b_satir(ad, r, terim):
    """IRR with 95% and 90% CI, 2-sided P value, and the equivalence test (0.80 to 1.25)."""
    b, se = r.params[terim], r.bse[terim]
    z90, z95 = stats.norm.ppf(0.95), stats.norm.ppf(0.975)
    return dict(analiz=ad, irr=np.exp(b), alt95=np.exp(b - z95 * se), ust95=np.exp(b + z95 * se),
                alt90=np.exp(b - z90 * se), ust90=np.exp(b + z90 * se), se_log=se,
                p_iki_yonlu=2 * stats.norm.sf(abs(b / se)),
                tost_esdeger=(np.exp(b - z90 * se) > 0.80) and (np.exp(b + z90 * se) < 1.25))
