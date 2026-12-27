"""Observed vs expected child casualties and deaths in motorcycle-involved crashes, 2020-2025.

P3a  child casualties: national monthly series, baseline 2013-2019 (trend + calendar month), Newey-West covariance (12 lags),
     999 parametric draws
P3b  child deaths: national annual series, baseline 2015-2019 (trend), draws from a t distribution with the residual df
P1, P2a, P2b  all ages, 2024-2025: injury crashes, deaths, and fatal crashes (province-level model, province-block bootstrap).
     They are used only for the Holm adjustment across the 5 tests of excess.
"""
import os
import sys

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.config import PROC, SEED
from motorx.excess import (B_YIL, ciz_ozet, fit_share, il_blok_bootstrap, karsi_olgusal, ozet, parametrik_ciz,
                           pearson_olcek)
from motorx.fault import holm
from motorx.io import log_block, write_table


def cocuk_ulusal(p):
    """National models P3a and P3b from the province x month panel."""
    u = p.groupby(["ay_donem", "yil", "ay"]).sum(numeric_only=True).reset_index()
    u["t"] = (u.yil - 2013) + (u.ay - 1) / 12
    a = u[u.yil >= 2015].groupby("yil")[["cocuk_olu_M", "cocuk_olu_N"]].sum().reset_index()
    a["t"] = a.yil - 2013
    out = []
    for kod, d, m, n, f in [("P3a", u, "cocuk_kazazede_M", "cocuk_kazazede_N", "t + C(ay)"),
                            ("P3b", a, "cocuk_olu_M", "cocuk_olu_N", "t")]:
        tb, w = d.yil <= 2019, d.yil >= 2020
        X = patsy.dmatrix(f, d[tb], return_type="dataframe")
        g = sm.GLM(np.column_stack([d.loc[tb, m], d.loc[tb, n]]).astype(float), X, family=sm.families.Binomial())
        if kod == "P3a":
            r = g.fit(scale=pearson_olcek(g), cov_type="HAC", cov_kwds={"maxlags": 12})
            opt = dict(B=999)
        else:
            r = g.fit(scale=pearson_olcek(g))
            opt = dict(B=B_YIL, sd=r.df_resid)
        o, c, fz, rrr = ozet(d, m, karsi_olgusal(r, X.design_info, d, n), w)
        cek = parametrik_ciz(r, X.design_info, d, m, n, w, seed=SEED, **opt)
        out.append(dict(sonuc=kod, gozlenen=o, beklenen=c, **ciz_ozet(cek, (fz, rrr))))
    return out


def il_duzeyi(d, m, n, formul, B=999):
    """Province-level share model with a province-block bootstrap; window 2024-2025."""
    tb, w = d.yil <= 2019, d.yil.isin([2024, 2025])
    r, di = fit_share(d, m, n, formul, tb, cluster="il_kodu")
    o, c, fz, rrr = ozet(d, m, karsi_olgusal(r, di, d, n), w)
    bs = il_blok_bootstrap(d, m, n, formul, tb, {"w": w}, B=B, seed=SEED)["w"]
    return dict(gozlenen=o, beklenen=c, **ciz_ozet(bs, (fz, rrr)))


def main():
    with log_block("07_observed_expected") as lg:
        p = pd.read_parquet(PROC / "panel_il_ay.parquet")
        sat = cocuk_ulusal(p)
        q = p.assign(t=p.t / 12.0)
        sat.append(dict(sonuc="P1", **il_duzeyi(q, "kaza_M", "kaza_N", "C(il_kodu) + t + C(ay)")))
        y = p[p.yil >= 2015].groupby(["il_kodu", "yil"])[["olu_M", "olu_N", "olumlu_kaza_M", "olumlu_kaza_N"]].sum().reset_index()
        y["t"] = y.yil - 2013
        for kod, s in [("P2a", "olu"), ("P2b", "olumlu_kaza")]:
            sat.append(dict(sonuc=kod, **il_duzeyi(y, f"{s}_M", f"{s}_N", "C(il_kodu) + t")))
        t = pd.DataFrame(sat)
        t["p_holm"] = holm(t.p_tek_yonlu)
        t["p_iki_yonlu"] = np.minimum(1, 2 * t.p_holm)
        write_table(t, "gozlenen_beklenen")
        lg.add(t[["sonuc", "rrr", "rrr_alt", "rrr_ust", "fazla", "p_holm", "p_iki_yonlu"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
