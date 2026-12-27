"""Administrative changes in police coverage and the October 2024 transfer of motorways to the gendarmerie.

Police share of the national totals by year, motorway crashes before and after the transfer, police crashes in provinces that became
metropolitan municipalities in 2014, and observed vs expected child casualties and deaths without motorway crashes."""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.config import EXTERNAL, PROC, SEED
from motorx.excess import B_YIL, ciz_ozet, karsi_olgusal, ozet, parametrik_ciz, pearson_olcek
from motorx.io import log_block, read_layer, write_table

S = {}
DEVIR = pd.Timestamp("2024-10-15")
KOL = ["kaza", "olu", "olumlu_kaza", "cocuk_kazazede", "cocuk_olu"]


def tuik_ulusal():
    """National crashes and deaths, police and gendarmerie combined (TurkStat)."""
    d = json.load(open(EXTERNAL / "raw_tuik" / "DF_TRAFIK_KAZA_OLU_YARALI_V2.jsonstat.json"))
    d = d.get("dataset", d)
    ids = d["id"]
    cat = {i: (list(d["dimension"][i]["category"]["index"]) if isinstance(d["dimension"][i]["category"]["index"], dict)
               else d["dimension"][i]["category"]["index"]) for i in ids}
    lab = {i: d["dimension"][i]["category"]["label"] for i in ids}
    rows = []
    for n, c in enumerate(itertools.product(*[cat[i] for i in ids])):
        v = d["value"][n] if isinstance(d["value"], list) else d["value"].get(str(n))
        if v is not None:
            rows.append({**{i: lab[i][x] for i, x in zip(ids, c)}, "v": float(v)})
    t = pd.DataFrame(rows)
    t = t[t.REF_AREA.eq("Türkiye")].assign(yil=lambda x: x.TIME_PERIOD.astype(int))
    g = lambda ind, dur=None: (t[t.TRAFIK_KAZA_GOSTERGE.eq(ind) & (t.KAZA_OLUM_DURUM.eq(dur) if dur else True)]
                               .groupby("yil").v.sum())
    return pd.DataFrame({"tuik_kaza": g("Number of Accidents Involving Death or Injury"),
                         "tuik_olu": g("Number of Persons Killed", "Total"),
                         "tuik_olu_yer": g("Number of Persons Killed", "At Accident Scene")})


def kapsam(ka):
    """Police share of national crashes, deaths, and deaths at the scene; gendarmerie = national - police."""
    p = ka.groupby("yil").agg(polis_kaza=("olu", "size"), polis_olu=("olu", "sum"), polis_olu_yer=("olu_kaza_yeri", "sum"))
    t = p.join(tuik_ulusal(), how="inner")
    for a in ("kaza", "olu", "olu_yer"):
        t[f"jandarma_{a}"] = t[f"tuik_{a}"] - t[f"polis_{a}"]
        t[f"polis_pay_{a}"] = 100 * t[f"polis_{a}"] / t[f"tuik_{a}"]
    t["polis_olu_100kaza"] = 100 * t.polis_olu / t.polis_kaza
    t["jandarma_olu_100kaza"] = 100 * t.jandarma_olu / t.jandarma_kaza
    t["jandarma_olu_yer_100kaza"] = 100 * t.jandarma_olu_yer / t.jandarma_kaza
    t["polis_olu_yer_100kaza"] = 100 * t.polis_olu_yer / t.polis_kaza
    t = t.reset_index()
    write_table(t.round(3), "oy_kapsam")
    x = t.set_index("yil")
    S["oy_polis_kaza_pay_1519_min"] = x.loc[2015:2019, "polis_pay_kaza"].min()
    S["oy_polis_kaza_pay_1519_max"] = x.loc[2015:2019, "polis_pay_kaza"].max()
    for y in (2017, 2018, 2023, 2025):
        S[f"oy_polis_kaza_pay_{y}"] = x.loc[y, "polis_pay_kaza"]
    for y in (2023, 2025):
        S[f"oy_jandarma_olu_yer_{y}"] = x.loc[y, "jandarma_olu_yer"]
        S[f"oy_jandarma_olu_yer_pay_{y}"] = 100 - x.loc[y, "polis_pay_olu_yer"]
    for y in (2024, 2025):
        S[f"oy_polis_olu_pay_{y}"] = x.loc[y, "polis_pay_olu"]
        S[f"oy_polis_olu_yer_pay_{y}"] = x.loc[y, "polis_pay_olu_yer"]
    S["oy_jandarma_polis_olu_kat_2025"] = x.loc[2025, "jandarma_olu_100kaza"] / x.loc[2025, "polis_olu_100kaza"]
    S["oy_jandarma_polis_olu_yer_kat_2025"] = x.loc[2025, "jandarma_olu_yer_100kaza"] / x.loc[2025, "polis_olu_yer_100kaza"]
    return t


def katman():
    """Crashes with series and motorway indicators, and child casualties."""
    ka = read_layer("kaza_feat", columns=["yil", "kaza_id", "ay_donem", "tarih", "il_kodu", "il_adi", "mod_kaza", "olu",
                                          "olu_kaza_yeri", "yol_sinifi"])
    ka["seri"] = ka.mod_kaza.map({"Motosiklet": "M", "Diğer": "N", "E-skuter": "E"})
    ka["oto"] = ka.yol_sinifi.eq("Otoyol")
    ka["tarih"] = pd.to_datetime(ka.tarih)
    ki = read_layer("kisi_feat", columns=["yil", "kaza_id", "yas", "sonuc", "olu"])
    ki = ki[ki.sonuc.isin(["Ölü", "Yaralı"]) & ki.yas.notna() & (ki.yas < 18)]
    ki = ki.merge(ka[["yil", "kaza_id", "il_kodu", "ay_donem", "seri", "oto"]], on=["yil", "kaza_id"])
    return ka, ki


def otoyol(ka, ki):
    """Crashes, deaths, and child casualties on motorways and other roads by year and series."""
    a = (ka[ka.seri.isin(["M", "N"])].groupby(["yil", "seri", "oto"])
         .agg(kaza=("olu", "size"), olu=("olu", "sum")).unstack("oto", fill_value=0))
    c = (ki[ki.seri.isin(["M", "N"])].groupby(["yil", "seri", "oto"])
         .agg(cocuk_kazazede=("olu", "size"), cocuk_olu=("olu", "sum")).unstack("oto", fill_value=0))
    t = a.join(c)
    t.columns = [f"{k}_{'otoyol' if o else 'diger_yol'}" for k, o in t.columns]
    t = t.reset_index()
    write_table(t, "oy_otoyol_yillik")
    x = t.set_index(["yil", "seri"])
    for y in (2023, 2025):
        for s in ("M", "N"):
            S[f"oy_oto_{s}_olu_{y}"] = x.loc[(y, s), "olu_otoyol"]
            S[f"oy_oto_{s}_kaza_{y}"] = x.loc[(y, s), "kaza_otoyol"]
            S[f"oy_oto_{s}_cocuk_olu_{y}"] = x.loc[(y, s), "cocuk_olu_otoyol"]
            S[f"oy_oto_{s}_cocuk_kz_{y}"] = x.loc[(y, s), "cocuk_kazazede_otoyol"]
        S[f"oy_oto_kaza_{y}"] = x.loc[(y, "M"), "kaza_otoyol"] + x.loc[(y, "N"), "kaza_otoyol"]
    n_ = x.xs("N", level="seri")
    for ad, (a_, b_) in {"1519": (2015, 2019), "2325": (2023, 2025)}.items():
        S[f"oy_cocuk_olu_N_otoyolsuz_{ad}"] = n_.loc[a_:b_, "cocuk_olu_diger_yol"].mean()
        S[f"oy_cocuk_olu_N_tum_{ad}"] = (n_.loc[a_:b_, "cocuk_olu_diger_yol"] + n_.loc[a_:b_, "cocuk_olu_otoyol"]).mean()
    S["oy_cocuk_kz_N_oto_1519"] = n_.loc[2015:2019, "cocuk_kazazede_otoyol"].mean()
    nd = lambda y: x.loc[(y, "N"), "olu_otoyol"] + x.loc[(y, "N"), "olu_diger_yol"]
    S["oy_N_olu_dusus_2325"] = nd(2023) - nd(2025)
    S["oy_N_olu_dusus_oto_pay"] = 100 * (S["oy_oto_N_olu_2023"] - S["oy_oto_N_olu_2025"]) / S["oy_N_olu_dusus_2325"]
    # motorway crashes per week, 4 weeks before and after October 15, 2024
    o = ka[ka.oto]
    once = o[o.tarih.between(DEVIR - pd.Timedelta(days=28), DEVIR - pd.Timedelta(days=1))]
    sonra = o[o.tarih.between(DEVIR, DEVIR + pd.Timedelta(days=27))]
    S["oy_oto_hafta_once"], S["oy_oto_hafta_sonra"] = len(once) / 4, len(sonra) / 4
    S["oy_oto_hafta_dusus_pct"] = 100 * (1 - len(sonra) / len(once))
    d23 = DEVIR - pd.DateOffset(years=1)       # same calendar weeks in 2023
    o23 = o[o.tarih.between(d23 - pd.Timedelta(days=28), d23 - pd.Timedelta(days=1))]
    s23 = o[o.tarih.between(d23, d23 + pd.Timedelta(days=27))]
    S["oy_oto_hafta_once_2023"], S["oy_oto_hafta_sonra_2023"] = len(o23) / 4, len(s23) / 4
    S["oy_oto_hafta_dusus_pct_2023"] = 100 * (1 - len(s23) / len(o23))
    # provinces with at least 50 motorway crashes in 2023, and those left with at most 5% of them in 2025
    il = o[o.yil.isin([2023, 2025])].groupby(["il_adi", "yil"]).size().unstack(fill_value=0)
    il = il[il[2023] >= 50]
    S["oy_oto_il_n"] = len(il)
    S["oy_oto_il_sifir"] = int((il[2025] <= 0.05 * il[2023]).sum())
    return t


ESKI_BS = [1, 6, 7, 16, 21, 25, 26, 27, 33, 34, 35, 38, 41, 42, 54, 55]          # metropolitan before 2014
YENI_BS = [9, 10, 20, 31, 44, 45, 46, 47, 48, 52, 59, 61, 63, 65]              # metropolitan since 2014


def buyuksehir():
    """Change in police crashes from 2013 to 2014 in the 14 provinces whose metropolitan limits were extended to the province limits on
    March 30, 2014, and in provinces that were not metropolitan."""
    k = read_layer("kaza_feat", columns=["yil", "il_kodu", "yerlesim_yeri"])
    k = k[k.yil.between(2013, 2014)]
    k["grup"] = np.select([k.il_kodu.isin(YENI_BS), k.il_kodu.isin(ESKI_BS)], ["yeni", "eski"], "diger")
    k["disi"] = k.yerlesim_yeri.eq("Yerl.Yeri Disi")
    t = k.groupby(["grup", "yil"]).agg(kaza=("disi", "size"), disi=("disi", "sum")).unstack("yil")
    for g in ("yeni", "diger"):
        S[f"oy_bs_{g}_kaza_1314"] = 100 * (t.loc[g, ("kaza", 2014)] / t.loc[g, ("kaza", 2013)] - 1)
        S[f"oy_bs_{g}_disi_1314"] = 100 * (t.loc[g, ("disi", 2014)] / t.loc[g, ("disi", 2013)] - 1)


def panel_otoyolsuz(ka, ki):
    """Province x month panel with and without motorway crashes."""
    p = pd.read_parquet(PROC / "panel_il_ay.parquet")
    key = ["il_kodu", "ay_donem"]
    o = ka[ka.oto & ka.seri.isin(["M", "N"])].assign(kaza=1, olumlu_kaza=lambda x: x.olu.gt(0).astype(int))
    oc = ki[ki.oto & ki.seri.isin(["M", "N"])].assign(cocuk_kazazede=1, cocuk_olu=lambda x: x.olu.astype(int))
    q = p.set_index(key).copy()
    for s in ("M", "N"):
        a = o[o.seri.eq(s)].groupby(key)[["kaza", "olu", "olumlu_kaza"]].sum()
        b = oc[oc.seri.eq(s)].groupby(key)[["cocuk_kazazede", "cocuk_olu"]].sum()
        for k in KOL:
            src = a if k in a.columns else b
            q[f"{k}_{s}"] = q[f"{k}_{s}"] - src[k].reindex(q.index, fill_value=0)
    assert (q[[f"{k}_{s}" for k in KOL for s in "MN"]] >= 0).all().all(), "negative cell"
    return p, q.reset_index()


def cocuk_ulusal(p, veri):
    """National models for child casualties (P3a) and child deaths (P3b), as in 07_observed_expected.py."""
    u = p.groupby(["ay_donem", "yil", "ay"]).sum(numeric_only=True).reset_index()
    u["t"] = (u.yil - 2013) + (u.ay - 1) / 12
    tb, w = u.yil <= 2019, u.yil >= 2020
    d = u[tb]
    X = patsy.dmatrix("t + C(ay)", d, return_type="dataframe")
    g = sm.GLM(np.column_stack([d.cocuk_kazazede_M, d.cocuk_kazazede_N]).astype(float), X, family=sm.families.Binomial())
    r = g.fit(scale=pearson_olcek(g), cov_type="HAC", cov_kwds={"maxlags": 12})
    cf = karsi_olgusal(r, X.design_info, u, "cocuk_kazazede_N")
    o, c, fz, rrr = ozet(u, "cocuk_kazazede_M", cf, w)
    cek = parametrik_ciz(r, X.design_info, u, "cocuk_kazazede_M", "cocuk_kazazede_N", w, B=999, seed=SEED)
    out = [dict(sonuc="P3a", veri=veri, gozlenen=o, beklenen=c, **ciz_ozet(cek, (fz, rrr)))]
    a = u[u.yil >= 2015].groupby("yil")[["cocuk_olu_M", "cocuk_olu_N"]].sum().reset_index()
    a["t"] = a.yil - 2013
    tba, wa = a.yil <= 2019, a.yil >= 2020
    X = patsy.dmatrix("t", a[tba], return_type="dataframe")
    g = sm.GLM(np.column_stack([a.loc[tba, "cocuk_olu_M"], a.loc[tba, "cocuk_olu_N"]]).astype(float), X,
               family=sm.families.Binomial())
    r = g.fit(scale=pearson_olcek(g))
    cf = karsi_olgusal(r, X.design_info, a, "cocuk_olu_N")
    o, c, fz, rrr = ozet(a, "cocuk_olu_M", cf, wa)
    cek = parametrik_ciz(r, X.design_info, a, "cocuk_olu_M", "cocuk_olu_N", wa, B=B_YIL, seed=SEED, sd=r.df_resid)
    out.append(dict(sonuc="P3b", veri=veri, gozlenen=o, beklenen=c, **ciz_ozet(cek, (fz, rrr))))
    return out


def duyarlilik(p, q):
    """Observed vs expected with and without motorway crashes."""
    satir = []
    for veri, pp in (("tum", p), ("otoyolsuz", q)):
        satir += cocuk_ulusal(pp, veri)
    t = pd.DataFrame(satir)
    write_table(t.round(4), "oy_duyarlilik")
    for _, r in t.iterrows():
        for a in ("rrr", "rrr_alt", "rrr_ust"):
            S[f"oy_{r.sonuc}_{r.veri}_{a}"] = r[a]
    x = t.set_index(["sonuc", "veri"]).rrr.unstack()
    fark = 100 * (x.otoyolsuz / x.tum - 1)
    for k, v in fark.items():
        S[f"oy_{k}_fark_pct"] = v
    return t


def main():
    with log_block("22_motorways") as lg:
        ka, ki = katman()
        lg.add(kapsam(ka).round(1).to_string(index=False))
        lg.add(otoyol(ka, ki).to_string(index=False))
        buyuksehir()
        p, q = panel_otoyolsuz(ka, ki)
        t = duyarlilik(p, q)
        lg.add(t[["sonuc", "veri", "rrr", "rrr_alt", "rrr_ust", "fazla"]].round(3).to_string(index=False))
        out = pd.DataFrame({"anahtar": list(S), "deger": [float(v) for v in S.values()]})
        write_table(out, "oy_sayilar")
        lg.add(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
