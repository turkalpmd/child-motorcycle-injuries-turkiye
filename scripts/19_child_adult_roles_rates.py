"""Observed vs expected child casualties by role, comparison with adults, severity, rate ratios, license status, and girls.

Joint model: binomial GLM with group x (level + calendar month [+ trend]), baseline 2013-2019, Driscoll-Kraay covariance (scores
of the same month are summed across groups, 12 lags), and 999 parametric draws; two baselines (trend, no trend).
Population-based rate ratios use a 95% CI scaled for overdispersion across 2015-2019 and a t distribution."""
import os
import sys

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx import reform as R
from motorx.config import PROC, SEED, TABLES
from motorx.excess import pearson_olcek
from motorx.io import log_block, read_layer, write_table
from motorx.nufus import cocuk_nufus, yetiskin_nufus

S = {}
T = lambda ad: pd.read_csv(TABLES / f"t_{ad}.csv")
PENCERE = {"2020-25": (2020, 2025), "2020-22": (2020, 2022), "2023-25": (2023, 2025)}
PK = {"2020-25": "", "2020-22": "_2022", "2023-25": "_2325"}       # key suffix


def kisiler():
    """Casualties of known age with role and child indicator."""
    k = read_layer("kisi_feat", columns=["yil", "ay_donem", "kaza_id", "arac_id", "rol", "yas", "sonuc", "arac_grubu",
                                         "mod_kaza", "cinsiyet", "agir_hasar", "olumlu"])
    k = k[k.sonuc.isin(["Ölü", "Yaralı"]) & k.mod_kaza.isin(["Motosiklet", "Diğer"]) & k.yas.notna()].copy()
    moto = k.arac_grubu.eq("Motosiklet/moped")
    sur = (k.rol == "Sürücü") & moto
    k["rg"] = np.select([sur & (k.yas < 16), sur, (k.rol == "Yolcu") & moto, k.rol.eq("Yaya")],
                        ["s16alti", "surucu", "moto_yolcu", "yaya"], "diger")
    k["cocuk"] = k.yas < 18
    return k


def aylik(k, maske_m, maske_n):
    """Monthly counts in motorcycle-involved (M) and other (N) crashes."""
    u = pd.DataFrame({"M": k[maske_m].groupby("ay_donem").size(), "N": k[maske_n].groupby("ay_donem").size()}).fillna(0)
    u = u.reset_index().rename(columns={"index": "ay_donem"})
    u["yil"] = u.ay_donem.str[:4].astype(int); u["ay"] = u.ay_donem.str[5:7].astype(int)
    u["t"] = (u.yil - 2013) + (u.ay - 1) / 12
    return u


def ortak(seriler, egim=True, B=999, bas=2013, son=2019):
    """Joint model for the monthly series in `seriler` ({group: monthly M/N}). Returns observed, expected, O/E, and excess (point
    estimates and draws) by group and window, and a yearly table."""
    d = pd.concat([u.assign(g=g) for g, u in seriler.items()], ignore_index=True)
    d = d[d.yil >= bas].reset_index(drop=True)
    d["t_idx"] = (d.yil - bas) * 12 + d.ay - 1
    tb = (d.yil <= son).to_numpy()
    X = patsy.dmatrix("0 + C(g) + C(g):C(ay)" + (" + C(g):t" if egim else ""), d[tb], return_type="dataframe")
    g = sm.GLM(np.column_stack([d.loc[tb, "M"], d.loc[tb, "N"]]).astype(float), X, family=sm.families.Binomial())
    r = g.fit(scale=pearson_olcek(g), cov_type="hac-groupsum",
              cov_kwds={"time": d.loc[tb, "t_idx"].to_numpy(), "maxlags": 12})
    Xa = patsy.build_design_matrices([X.design_info], d, return_type="dataframe")[0].to_numpy()
    cf = d.N.to_numpy(float) * np.exp(Xa @ r.params.to_numpy())
    beta = np.random.default_rng(SEED).multivariate_normal(r.params.to_numpy(), r.cov_params().to_numpy(), size=B)
    cfb = d.N.to_numpy(float)[:, None] * np.exp(Xa @ beta.T)
    ob = d.M.to_numpy(float)
    out = {}
    for gr in seriler:
        for pn, (a, b) in PENCERE.items():
            w = ((d.g == gr) & d.yil.between(a, b)).to_numpy()
            o, c, cb = ob[w].sum(), cf[w].sum(), cfb[w].sum(0)
            out[(gr, pn)] = dict(gozlenen=o, beklenen=c, rrr=o / c, cek=o / cb, fazla=o - c, fazla_cek=o - cb)
    yil = pd.DataFrame({"g": d.g, "yil": d.yil, "gozlenen": ob, "beklenen": cf}).groupby(["g", "yil"]).sum().reset_index()
    return out, yil


def ozetle(x):
    """Point estimates with 95% intervals."""
    return dict(gozlenen=x["gozlenen"], beklenen=x["beklenen"], rrr=x["rrr"], rrr_alt=np.percentile(x["cek"], 2.5),
                rrr_ust=np.percentile(x["cek"], 97.5), fazla=x["fazla"], fazla_alt=np.percentile(x["fazla_cek"], 2.5),
                fazla_ust=np.percentile(x["fazla_cek"], 97.5))


def cocuk_yetiskin(k, lg):
    """Children and adults in the same role; child/adult ratio of the O/E ratios."""
    mk, nk = k.mod_kaza.eq("Motosiklet"), k.mod_kaza.eq("Diğer")
    roller = {"surucu": k.rg.isin(["s16alti", "surucu"]), "moto_yolcu": k.rg.eq("moto_yolcu"),
              "tum_yolcu": k.rol.eq("Yolcu"), "yaya": k.rg.eq("yaya")}
    rows = []
    for rol, rm in roller.items():
        ser = {"cocuk": aylik(k, mk & k.cocuk & rm, nk & k.cocuk), "yetiskin": aylik(k, mk & ~k.cocuk & rm, nk & ~k.cocuk)}
        for taban, eg in [("egim", True), ("duz", False)]:
            o, _ = ortak(ser, egim=eg)
            for pn in PENCERE:
                c, a = o[("cocuk", pn)], o[("yetiskin", pn)]
                cek = c["cek"] / a["cek"]
                x = dict(rol=rol, taban=taban, pencere=pn, **{f"c_{kk}": v for kk, v in ozetle(c).items()},
                         **{f"a_{kk}": v for kk, v in ozetle(a).items()}, oran=c["rrr"] / a["rrr"],
                         oran_alt=np.percentile(cek, 2.5), oran_ust=np.percentile(cek, 97.5))
                rows.append(x)
                s = PK[pn]
                for grp, pre in (("cocuk", "c_"), ("yetiskin", "a_")):
                    for kk in ("gozlenen", "rrr", "rrr_alt", "rrr_ust", "fazla", "fazla_alt", "fazla_ust"):
                        S[f"jt_{grp}_{rol}_{taban}{s}_{kk}"] = x[f"{pre}{kk}"]
                for kk in ("oran", "oran_alt", "oran_ust"):
                    S[f"jt_{kk}_{rol}_{taban}{s}"] = x[kk]
    t = pd.DataFrame(rows)
    write_table(t, "jt_cocuk_yetiskin")
    z = t[t.pencere == "2020-25"]
    for ad, sec in [("min", z.oran.min()), ("max", z.oran.max())]:
        S[f"jt_oran_{ad}"] = sec
    zc = z[z.rol.isin(["surucu", "tum_yolcu", "yaya"])]
    S["jt_oe_c_min"], S["jt_oe_c_max"] = zc.c_rrr.min(), zc.c_rrr.max()
    S["jt_oran_min3"], S["jt_oran_max3"] = zc.oran.min(), zc.oran.max()
    for rol in roller:
        zz = z[z.rol == rol]
        S[f"jt_oran_{rol}_min"], S[f"jt_oran_{rol}_max"] = zz.oran.min(), zz.oran.max()
    lg.add(z[["rol", "taban", "c_rrr", "a_rrr", "oran", "oran_alt", "oran_ust"]].round(3).to_string(index=False))


def cocuk_rol(k, lg):
    """Child casualties by role. Controls: all children in other crashes; `_es`: children in the same role; `agir`: crashes with severe
    vehicle damage."""
    mk, nk = k.mod_kaza.eq("Motosiklet"), k.mod_kaza.eq("Diğer")
    ag = k.agir_hasar.fillna(False).astype(bool)
    hep = pd.Series(True, index=k.index)
    nsur, nyol, nyay = k.rol.eq("Sürücü"), k.rol.eq("Yolcu"), k.rol.eq("Yaya")
    oto, bis = k.arac_grubu.eq("Otomobil"), k.arac_grubu.eq("Bisiklet")
    roller = {"s16alti": (k.rg.eq("s16alti"), hep), "s1617": (k.rg.eq("surucu"), hep), "moto_yolcu": (k.rg.eq("moto_yolcu"), hep),
              "tum_yolcu": (k.rol.eq("Yolcu"), hep), "yaya": (k.rg.eq("yaya"), hep), "oto_ici": (oto, hep),
              "bisiklet": (bis, hep), "tum": (hep, hep), "agir": (ag, ag),
              "s16alti_es": (k.rg.eq("s16alti"), nsur), "s1617_es": (k.rg.eq("surucu"), nsur),
              "moto_yolcu_es": (k.rg.eq("moto_yolcu"), nyol), "yaya_es": (k.rg.eq("yaya"), nyay)}
    rows, yil = [], []
    for rol, (rm, nm) in roller.items():
        ser = {"c": aylik(k, mk & k.cocuk & rm, nk & k.cocuk & nm)}
        tabanlar = [("egim", True, 2019), ("duz", False, 2019)]
        if rol in ("s16alti", "s1617", "tum_yolcu", "yaya", "tum"):
            tabanlar.append(("egim18", True, 2018))
        for taban, eg, son in tabanlar:
            o, yy = ortak(ser, egim=eg, son=son)
            for pn in PENCERE:
                x = ozetle(o[("c", pn)])
                rows.append(dict(rol=rol, taban=taban, pencere=pn, **x))
                for kk, v in x.items():
                    S[f"jt_c_{rol}_{taban}{PK[pn]}_{kk}"] = v
            if son == 2019:
                yil.append(yy.drop(columns="g").assign(rol=rol, taban=taban))
    t = pd.DataFrame(rows)
    write_table(t, "jt_cocuk_rol")
    yt = pd.concat(yil)
    write_table(yt, "jt_rol_yillik")
    y = yt[yt.rol.eq("tum") & yt.taban.eq("egim")].set_index("yil")
    fazla = (y.gozlenen - y.beklenen).loc[2020:2025]
    S.update(jf_cocuk_M_dusus_pct=100 * (1 - y.gozlenen[2020] / y.gozlenen[2019]),
             jf_cocuk_cf_dusus_pct=100 * (1 - y.beklenen[2020] / y.beklenen[2019]),
             jf_cocuk_fazla_2020_pct=100 * fazla[2020] / fazla.sum())
    for taban in ("egim", "duz"):
        top = S[f"jt_c_tum_{taban}_fazla"]
        for rol in ("s16alti", "s1617", "tum_yolcu", "yaya"):
            S[f"jt_pay_{rol}_{taban}"] = 100 * S[f"jt_c_{rol}_{taban}_fazla"] / top
    lg.add(t[t.pencere == "2020-25"][["rol", "taban", "rrr", "rrr_alt", "rrr_ust", "fazla"]].round(3).to_string(index=False))


def agirlik_katman(k, lg):
    """Child casualties by crash severity (baseline 2015-2019): fatal, severe damage without death, minor damage only."""
    mk, nk = k.mod_kaza.eq("Motosiklet"), k.mod_kaza.eq("Diğer")
    c = k.cocuk & (k.yil >= 2015)
    ol = k.olumlu.fillna(False).astype(bool); ag = k.agir_hasar.fillna(False).astype(bool)
    kat = {"olumlu": ol, "agir_olumsuz": ag & ~ol, "hafif": ~ag & ~ol, "tum": pd.Series(True, index=k.index)}
    rows, cek = [], {}
    for ad, km in kat.items():
        ser = {"c": aylik(k, mk & c & km, nk & c & km)}
        for taban, eg in [("egim", True), ("duz", False)]:
            o, _ = ortak(ser, egim=eg, bas=2015)
            x = o[("c", "2020-25")]
            cek[(ad, taban)] = x["cek"]
            rows.append(dict(katman=ad, taban=taban, **ozetle(x)))
            for kk in ("rrr", "rrr_alt", "rrr_ust", "gozlenen"):
                S[f"jt_kat_{ad}_{taban}_{kk}"] = rows[-1][kk]
    for taban in ("egim", "duz"):
        r = cek[("hafif", taban)] / cek[("olumlu", taban)]
        o = S[f"jt_kat_hafif_{taban}_rrr"] / S[f"jt_kat_olumlu_{taban}_rrr"]
        rows.append(dict(katman="oran hafif / ölümlü", taban=taban, rrr=o, rrr_alt=np.percentile(r, 2.5),
                         rrr_ust=np.percentile(r, 97.5)))
        S[f"jt_kat_oran_{taban}"], S[f"jt_kat_oran_{taban}_alt"], S[f"jt_kat_oran_{taban}_ust"] = (
            o, np.percentile(r, 2.5), np.percentile(r, 97.5))
    t = pd.DataFrame(rows)
    write_table(t, "jt_katman")
    lg.add(t.round(3).to_string(index=False))


def nufus():
    """Mid-year population: children aged 1-17 years and adults."""
    return cocuk_nufus(), yetiskin_nufus()


def hiz_orani(n, p, d1, d0=(2015, 2019)):
    """Ratio of period rates. On the log scale SE = sqrt(phi (1/C1 + 1/C0)); phi = Pearson chi-square / df of the 2015-2019 yearly counts
    (at least 1)."""
    y0, q0 = n.loc[d0[0]:d0[1]], p.loc[d0[0]:d0[1]]
    mu = q0 * y0.sum() / q0.sum()
    phi = max(1.0, float(((y0 - mu) ** 2 / mu).sum() / (len(y0) - 1)))
    c1, c0 = n.loc[d1[0]:d1[1]].sum(), y0.sum()
    rr = (c1 / p.loc[d1[0]:d1[1]].sum()) / (c0 / q0.sum())
    se = np.sqrt(phi * (1 / c1 + 1 / c0))
    q = stats.t.ppf(0.975, max(len(y0) - 1, 1))
    return dict(rr=rr, alt=rr * np.exp(-q * se), ust=rr * np.exp(q * se), phi=phi, se=se, c1=c1, c0=c0, q=q)


def hiz_oranlari(k, lg):
    """Rate ratios (2025, 2023-2025, and 2020-2025 vs 2015-2019), yearly rates, deaths, and case fatality."""
    cn, an = nufus()
    m = k[k.mod_kaza.eq("Motosiklet")]
    kz_c, kz_a = m[m.cocuk].groupby("yil").size(), m[~m.cocuk].groupby("yil").size()
    p = pd.read_parquet(PROC / "panel_il_ay.parquet").groupby("yil")[
        ["cocuk_olu_M", "cocuk_olu_N", "cocuk_kazazede_M", "cocuk_kazazede_N"]].sum()
    seri = {"kz_c": (kz_c, cn), "kz_a": (kz_a, an), "olu_c_M": (p.cocuk_olu_M, cn), "olu_c_N": (p.cocuk_olu_N, cn),
            "olu_c_tum": (p.cocuk_olu_M + p.cocuk_olu_N, cn), "kz_c_tum": (p.cocuk_kazazede_M + p.cocuk_kazazede_N, cn)}
    o = T("jp_oran")
    for g in ["0-4", "5-9", "10-14", "15-17"]:
        a_ = o[o.yas_grubu == g].set_index("yil")
        seri[f"kz_c_{g.replace('-', '_')}"] = (a_.moto, a_.nufus)
    rl = {"surucu": m.rg.isin(["s16alti", "surucu"]), "yolcu": m.rol.eq("Yolcu"), "yaya": m.rg.eq("yaya")}
    for rol, rm in rl.items():
        seri[f"kz_c_{rol}"] = (m[rm & m.cocuk].groupby("yil").size(), cn)
        seri[f"kz_a_{rol}"] = (m[rm & ~m.cocuk].groupby("yil").size(), an)
    rows = []
    for ad, (n, q) in seri.items():
        for dn, d1 in [("2025", (2025, 2025)), ("2325", (2023, 2025)), ("2025d", (2020, 2025))]:
            x = hiz_orani(n, q, d1)
            rows.append(dict(seri=ad, donem=dn, **x))
            S[f"jt_rr_{ad}_{dn}"], S[f"jt_rr_{ad}_{dn}_alt"], S[f"jt_rr_{ad}_{dn}_ust"] = x["rr"], x["alt"], x["ust"]
    t = pd.DataFrame(rows)
    ag_ = t[t.seri.str.match(r"kz_c_\d") & (t.donem == "2025")]
    S["jt_rr_yasg_2025_min"], S["jt_rr_yasg_2025_max"] = ag_.rr.min(), ag_.rr.max()
    for dn in ("2025", "2325"):
        c, a = t[(t.seri == "kz_c") & (t.donem == dn)].iloc[0], t[(t.seri == "kz_a") & (t.donem == dn)].iloc[0]
        o, se, q = c.rr / a.rr, np.sqrt(c.se ** 2 + a.se ** 2), max(c.q, a.q)
        S[f"jt_rr_oran_{dn}"], S[f"jt_rr_oran_{dn}_alt"], S[f"jt_rr_oran_{dn}_ust"] = o, o * np.exp(-q * se), o * np.exp(q * se)
        t.loc[len(t)] = dict(seri="kz_c / kz_a", donem=dn, rr=o, alt=o * np.exp(-q * se), ust=o * np.exp(q * se))
    kp = T("kapsam_tuik").set_index("yil").kapsam_arac_moto
    S["jt_kapsam_moto_1519"], S["jt_kapsam_moto_2025"] = 100 * kp.loc[2015:2019].mean(), 100 * kp.loc[2025]
    S["jt_rr_kz_c_2025_kapsam"] = S["jt_rr_kz_c_2025"] * kp.loc[2015:2019].mean() / kp.loc[2025]
    write_table(t, "jt_hiz_orani")
    yl = pd.DataFrame({"cocuk_moto_100k": 1e5 * kz_c / cn, "yetiskin_moto_100k": 1e5 * kz_a / an,
                       "cocuk_tum_100k": 1e5 * (p.cocuk_kazazede_M + p.cocuk_kazazede_N) / cn,
                       "cocuk_olu_moto": p.cocuk_olu_M, "cocuk_olu_diger": p.cocuk_olu_N,
                       "cocuk_olu_tum_1m": 1e6 * (p.cocuk_olu_M + p.cocuk_olu_N) / cn}).loc[2013:2025]
    write_table(yl.reset_index().rename(columns={"index": "yil"}), "jt_hiz_yillik")
    S["jt_cocuk_nufus_pay_1519"] = 100 * cn.loc[2015:2019].sum() / (cn + an).loc[2015:2019].sum()
    S["jt_cocuk_nufus_pay_2025"] = 100 * cn.loc[2025] / (cn + an).loc[2025]
    S["jt_hiz_a_1519"] = 1e5 * kz_a.loc[2015:2019].sum() / an.loc[2015:2019].sum()
    S["jt_hiz_a_2025"] = 1e5 * kz_a.loc[2025] / an.loc[2025]
    S["jt_hiz_c_tum_1519"] = 1e5 * (p.cocuk_kazazede_M + p.cocuk_kazazede_N).loc[2015:2019].sum() / cn.loc[2015:2019].sum()
    S["jt_hiz_c_tum_2025"] = 1e5 * (p.cocuk_kazazede_M + p.cocuk_kazazede_N).loc[2025] / cn.loc[2025]
    for dn, (a_, b_) in {"1519": (2015, 2019), "2022": (2020, 2022), "2325": (2023, 2025)}.items():
        S[f"jt_olu_M_{dn}"] = p.cocuk_olu_M.loc[a_:b_].mean()
        S[f"jt_olu_N_{dn}"] = p.cocuk_olu_N.loc[a_:b_].mean()
        S[f"jt_olu_tum_{dn}"] = (p.cocuk_olu_M + p.cocuk_olu_N).loc[a_:b_].mean()
        S[f"jt_olu_M_pay_{dn}"] = 100 * p.cocuk_olu_M.loc[a_:b_].sum() / (p.cocuk_olu_M + p.cocuk_olu_N).loc[a_:b_].sum()
    for y_ in range(2015, 2026):
        S[f"jt_olu_M_y{y_}"] = p.cocuk_olu_M.loc[y_]
    for dn, (a_, b_) in {"1519": (2015, 2019), "2025d": (2020, 2025)}.items():   # case fatality among police-recorded casualties
        for m_ in ("M", "N"):
            S[f"jt_cfr_{m_}_{dn}"] = 100 * p[f"cocuk_olu_{m_}"].loc[a_:b_].sum() / p[f"cocuk_kazazede_{m_}"].loc[a_:b_].sum()
    lg.add(t.round(3).to_string(index=False))


def ehliyet(k, lg):
    """License status (yes, no, unknown) of riders aged 14-17 years, and the reform analysis for unlicensed riders."""
    a = read_layer("arac_feat", columns=["yil", "kaza_id", "arac_id", "belge"])
    s = k[(k.rol == "Sürücü") & k.arac_grubu.eq("Motosiklet/moped") & k.yas.between(14, 17)]
    s = s.merge(a, on=["yil", "kaza_id", "arac_id"], how="left")
    s["b3"] = np.select([s.belge.eq("Var"), s.belge.eq("Yok")], ["var", "yok"], "bilinmiyor")
    s["yas"] = s.yas.astype(int)
    y = s.groupby(["yil", "yas", "b3"]).size().unstack(["yas", "b3"], fill_value=0)
    y = y.reindex(columns=pd.MultiIndex.from_product([[14, 15, 16, 17], ["var", "yok", "bilinmiyor"]]), fill_value=0)
    t = y.copy(); t.columns = [f"y{a_}_{b_}" for a_, b_ in t.columns]
    write_table(t.reset_index(), "jt_ehliyet")
    for ya in (16, 17):
        for dn, (a_, b_) in {"1319": (2013, 2019), "2025d": (2020, 2025)}.items():
            z = y.loc[a_:b_, ya].sum()
            S[f"jt_bilinmiyor_pct_{ya}_{dn}"] = 100 * z["bilinmiyor"] / z.sum()
    z = y.loc[:, [16, 17]].T.groupby(level=1).sum().T
    for dn, (a_, b_) in {"1319": (2013, 2019), "2025d": (2020, 2025)}.items():
        zz = z.loc[a_:b_].sum()
        S[f"jt_belge_1617_{dn}"] = 100 * zz["var"] / (zz["var"] + zz["yok"])
        S[f"jt_bilinmiyor_1617_{dn}"] = 100 * zz["bilinmiyor"] / zz.sum()
    on, son = y.loc[2013:2015].mean(), y.loc[2016:2019].mean()
    kat15 = son[(15, "yok")] / on[(15, "yok")]
    S["jt_rb_kat15"] = kat15
    for b_ in ("yok", "var", "bilinmiyor"):
        S[f"jt_rb_16_{b_}_1315"], S[f"jt_rb_16_{b_}_1619"] = on[(16, b_)], son[(16, b_)]
        S[f"jt_rb_16_{b_}_fazla"] = son[(16, b_)] - on[(16, b_)] * kat15
    top = sum(S[f"jt_rb_16_{b_}_fazla"] for b_ in ("yok", "var", "bilinmiyor"))
    S["jt_rb_yok_pay_pct"] = 100 * S["jt_rb_16_yok_fazla"] / top
    for ya in (14, 15):
        S[f"jt_rb_{ya}_kat_2025"] = y.loc[2025, (ya, slice(None))].sum() / y.loc[2013:2015, ya].sum(axis=1).mean()
    # upper bound: riders of unknown license status are counted as unlicensed
    kk = read_layer("kisi_feat", columns=["yas", "rol", "arac_grubu", "sonuc", "ay_donem", "yil", "kaza_id", "arac_id"])
    kk = kk[kk.yas.isin([14, 15, 16]) & kk.sonuc.isin(["Ölü", "Yaralı"])].merge(a, on=["yil", "kaza_id", "arac_id"], how="left")
    sur = (kk.rol == "Sürücü") & kk.arac_grubu.eq("Motosiklet/moped")
    kk["mod"] = np.select([sur, kk.rol.eq("Yaya"), (kk.rol == "Sürücü") & kk.arac_grubu.eq("Bisiklet"), kk.rol.eq("Yolcu")],
                          R.MODLAR, default="diger")
    kk = kk[kk["mod"] != "diger"].copy(); kk["yas"] = kk.yas.astype(int)
    rows = []
    for ad, alt in [("yalnız ehliyetsiz (yok)", kk[~(sur.loc[kk.index] & ~kk.belge.eq("Yok"))]),
                    ("ehliyetsiz veya bilinmiyor", kk[~(sur.loc[kk.index] & kk.belge.eq("Var"))])]:
        p = R.panel(alt, "2013-01", "2019-12")
        p["d"] = ((p.yas == 16) & (p["mod"] == "moto_surucu") & (p.ay_donem >= "2016-01")).astype(int)
        rows.append(R.b_satir(ad, R.fit(p, "d"), "d"))
    rb = pd.DataFrame(rows)
    write_table(rb, "jt_rb_ddd")
    S["jt_rb_ust_irr"], S["jt_rb_ust_alt"], S["jt_rb_ust_ust"] = rb.irr.iloc[1], rb.alt95.iloc[1], rb.ust95.iloc[1]
    lg.add(t.loc[:, [c for c in t.columns if c.startswith("y16")]].to_string())
    lg.add(rb[["analiz", "irr", "alt95", "ust95"]].round(3).to_string(index=False))


def kusur_tutarlilik(lg):
    """Consistency of quasi-induced exposure: age distribution of not-at-fault riders by type of the other vehicle."""
    c = read_layer("cift", columns=["arac_grubu", "karsi_arac_grubu", "surucu_yas", "belge", "uygun_F1", "kusurlu_F1"])
    d = c[c.uygun_F1 & ~c.kusurlu_F1 & c.arac_grubu.eq("Motosiklet/moped") & c.surucu_yas.notna()].copy()
    d["yg"] = pd.cut(d.surucu_yas, [-1, 15, 17, 24, 34, 54, 64, 120],
                     labels=["<16", "16-17", "18-24", "25-34", "35-54", "55-64", "65+"])
    kars = ["Otomobil", "Motosiklet/moped", "Diğer araç", "Bisiklet"]
    d = d[d.karsi_arac_grubu.isin(kars)]
    t = (pd.crosstab(d.karsi_arac_grubu, d.yg, normalize="index") * 100).loc[kars]
    t.insert(0, "n", d.karsi_arac_grubu.value_counts().loc[kars])
    t["belgesiz_pct"] = d.groupby("karsi_arac_grubu").belge.apply(lambda s_: 100 * s_.eq("Yok").mean()).loc[kars]
    ct = pd.crosstab(d[d.karsi_arac_grubu.isin(kars[:2])].karsi_arac_grubu, d[d.karsi_arac_grubu.isin(kars[:2])].yg)
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    V = np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1)))
    write_table(t.reset_index(), "jt_qie_tutarlilik")
    e = c[c.uygun_F1 & c.arac_grubu.eq("Motosiklet/moped")]
    S["jt_qie_n_lt16"], S["jt_qie_n_1617"] = int((e.surucu_yas < 16).sum()), int(e.surucu_yas.between(16, 17).sum())
    S["jt_qie_cift_tum"] = len(c) // 2
    S.update(jt_qie_lt16_oto=t.loc["Otomobil", "<16"], jt_qie_lt16_moto=t.loc["Motosiklet/moped", "<16"],
             jt_qie_1617_oto=t.loc["Otomobil", "16-17"], jt_qie_1617_moto=t.loc["Motosiklet/moped", "16-17"],
             jt_qie_p=p, jt_qie_V=V, jt_qie_chi2=chi2, jt_qie_df=dof)
    q = T("aile_Q").set_index("hipotez")
    S["jt_q2_evalue"], S["jt_q2_evalue_ga"] = q.loc["Q2", "E_deger"], q.loc["Q2", "E_deger_GA"]
    lg.add(t.round(2).to_string()); lg.add(f"chi-square {chi2:.1f} (df {dof}), P = {p:.3f}, Cramér V = {V:.4f}")


def kiz_cocuk(k, lg):
    """Girls by role and year; share of girls among child riders."""
    m = k[k.mod_kaza.eq("Motosiklet") & k.cocuk]
    S["jt_cinsiyet_dolu_min"] = 100 * m.groupby("yil").cinsiyet.apply(lambda s_: s_.isin(["Erkek", "Kadin"]).mean()).min()
    kiz = m[m.cinsiyet.eq("Kadin")]
    kiz = kiz.assign(rg=kiz.rg.replace({"surucu": "s1617"}))
    t = kiz.groupby(["yil", "rg"]).size().unstack(fill_value=0)
    write_table(t.reset_index(), "jt_kiz")
    for rol in ("s16alti", "s1617", "moto_yolcu", "yaya"):
        S[f"jt_kiz_{rol}_1519"], S[f"jt_kiz_{rol}_2025"] = t.loc[2015:2019, rol].mean(), t.loc[2025, rol]
    er = m[m.cinsiyet.eq("Erkek")].assign(rg=lambda z: z.rg.replace({"surucu": "s1617"}))
    te = er.groupby(["yil", "rg"]).size().unstack(fill_value=0)
    for rol in ("s16alti", "s1617"):
        S[f"jt_erkek_{rol}_1519"], S[f"jt_erkek_{rol}_2025"] = te.loc[2015:2019, rol].mean(), te.loc[2025, rol]
    sur = m[m.rg.isin(["s16alti", "surucu"])]
    S["jt_erkek_n"] = int(m.cinsiyet.eq("Erkek").sum())
    d = m[m.yil.ge(2020)]
    olu = d.sonuc.eq("Ölü")
    S["jt_surucu_olu_pay_2025d"] = 100 * (olu & d.rg.isin(["s16alti", "surucu"])).sum() / olu.sum()
    yo = d[d.rg.eq("moto_yolcu")]
    S["jt_yolcu_le11_pct"] = 100 * yo.yas.le(11).mean()
    S["jt_kiz_surucu_pay_1519"] = 100 * sur[sur.yil.between(2015, 2019)].cinsiyet.eq("Kadin").mean()
    S["jt_kiz_surucu_pay_2025"] = 100 * sur[sur.yil == 2025].cinsiyet.eq("Kadin").mean()
    lg.add(t.to_string())


def yas_sifir(lg):
    """Passengers and pedestrians recorded as age 0, which data preparation treats as missing."""
    y = pd.read_parquet(PROC / "yoya.parquet", columns=["yil", "kaza_id", "arac_id", "YoyaYaşı", "rol", "Yoya_Kazasonucu"])
    y = y[y.YoyaYaşı.eq(0) & y.Yoya_Kazasonucu.isin(["1-Ölü", "2-Yarali"])]
    kf = read_layer("kaza_feat", columns=["yil", "kaza_id", "mod_kaza"])
    a = read_layer("arac_feat", columns=["yil", "kaza_id", "arac_id", "arac_grubu"])
    y = y.merge(kf, on=["yil", "kaza_id"], how="left").merge(a, on=["yil", "kaza_id", "arac_id"], how="left")
    m = y[y.mod_kaza.eq("Motosiklet")]
    S.update(jt_yas0_tum=len(y), jt_yas0_M=len(m), jt_yas0_M_olu=int(m.Yoya_Kazasonucu.eq("1-Ölü").sum()),
             jt_yas0_M_moto_yolcu=int((m.rol.eq("Yolcu") & m.arac_grubu.eq("Motosiklet/moped")).sum()),
             jt_yas0_N=int(y.mod_kaza.eq("Diğer").sum()))
    lg.add(f"casualties recorded as age 0: {len(y)}; in motorcycle-involved crashes {len(m)} "
           f"(motorcycle passengers {S['jt_yas0_M_moto_yolcu']}, deaths {S['jt_yas0_M_olu']})")


def yolcu_arac(k, lg):
    """Passenger casualties in motorcycle-involved crashes by the vehicle to which they were assigned."""
    m = k[k.mod_kaza.eq("Motosiklet") & k.rol.eq("Yolcu")]
    grp = np.select([m.arac_grubu.eq("Motosiklet/moped"), m.arac_grubu.eq("Otomobil")], ["moto", "oto"], "diger")
    y = m.groupby([m.yil, grp]).size().unstack(fill_value=0).add_prefix("tum_")
    yc = m[m.cocuk].groupby([m[m.cocuk].yil, grp[m.cocuk.to_numpy()]]).size().unstack(fill_value=0).add_prefix("cocuk_")
    yy = y.join(yc).reset_index().rename(columns={"index": "yil"})
    write_table(yy, "jt_yolcu_arac")
    lg.add(yy.to_string(index=False))


def main():
    with log_block("19_child_adult_roles_rates") as lg:
        k = kisiler()
        cocuk_yetiskin(k, lg)
        cocuk_rol(k, lg)
        agirlik_katman(k, lg)
        hiz_oranlari(k, lg)
        ehliyet(k, lg)
        kusur_tutarlilik(lg)
        kiz_cocuk(k, lg)
        yas_sifir(lg)
        yolcu_arac(k, lg)
        out = pd.DataFrame({"anahtar": list(S), "deger": [float(v) for v in S.values()]})
        write_table(out, "jt_sayilar")


if __name__ == "__main__":
    main()
