"""Clinical and descriptive tables for child casualties and deaths in motorcycle-involved crashes.

Deaths by role, provinces, timing, vehicle and license, rates by role, hour of the crash, license status by period, place of
death, death rate ratios with alternative baselines, and the role rows of Table 1."""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.config import IL_ADI, TABLES
from motorx.io import log_block, read_layer, write_table
from motorx.nufus import cocuk_nufus

S = {}
DONEM = lambda y: np.select([y.between(2015, 2019), y.between(2020, 2022), y.ge(2023)], ["2015-19", "2020-22", "2023-25"],
                            "2013-14")


def kisiler():
    """Casualties in motorcycle-involved crashes with role, period, and vehicle data."""
    k = read_layer("kisi_feat", columns=["yil", "kaza_id", "arac_id", "il_kodu", "rol", "yas", "sonuc", "arac_grubu",
                                         "mod_kaza", "cinsiyet", "saat", "okul_donemi", "karanlik", "tarih", "n_arac",
                                         "olum_yeri", "olu_kaza_yeri", "olu_hastane", "kullanim_amaci"])
    k = k[k.sonuc.isin(["Ölü", "Yaralı"]) & k.mod_kaza.eq("Motosiklet") & k.yas.notna()].copy()
    moto = k.arac_grubu.eq("Motosiklet/moped")
    sur = k.rol.eq("Sürücü") & moto
    k["rg"] = np.select([sur & (k.yas < 16), sur & (k.yas < 18), sur, k.rol.eq("Yolcu"), k.rol.eq("Yaya")],
                        ["s16alti", "s1617", "yetiskin_surucu", "yolcu", "yaya"], "diger")
    k["olu"] = k.sonuc.eq("Ölü")
    k["donem"] = DONEM(k.yil)
    a = read_layer("arac_feat", columns=["yil", "kaza_id", "arac_id", "surucu_yas", "moto_sinif", "tescil", "sigorta",
                                         "belge"])
    k = k.merge(a, on=["yil", "kaza_id", "arac_id"], how="left")
    return k


def pct(x):
    """Percentage of true values."""
    return 100 * x.mean() if len(x) else np.nan


def olum_profili(k, lg):
    """Children who died, by role, 2015-2025. Percentages are left empty when there were fewer than 5 deaths."""
    c = k[(k.yas < 18) & k.yil.ge(2015)].copy()
    c.loc[c.rg.eq("yetiskin_surucu"), "rg"] = "diger"
    sat = []
    for rg in ["s16alti", "s1617", "yolcu", "yaya", "tum"]:
        z = c if rg == "tum" else c[c.rg.eq(rg)]
        o = z[z.olu]
        r = dict(rol=rg, olu_n=len(o), kazazede_n=len(z), olgu_olum_100=100 * len(o) / len(z))
        for dn, (b, s) in {"2015-19": (2015, 2019), "2020-22": (2020, 2022), "2023-25": (2023, 2025)}.items():
            r[f"olu_yillik_{dn}"] = o.yil.between(b, s).sum() / (s - b + 1)
        yeterli = len(o) >= 5
        f = lambda m: pct(m) if yeterli else np.nan
        r.update(kiz_pct=f(o.cinsiyet.eq("Kadin")), yas_medyan=o.yas.median(), yas_q1=o.yas.quantile(.25),
                 yas_q3=o.yas.quantile(.75), tek_arac_pct=f(o.n_arac.eq(1)), karanlik_pct=f(o.karanlik.fillna(False)),
                 olay_yeri_pct=f(o.olu_kaza_yeri.fillna(0).gt(0)),
                 moto_kz_moped_pct=np.nan, tescilsiz_pct=np.nan, sigortasiz_pct=np.nan, ehliyetsiz_pct=np.nan)
        if rg in ("s16alti", "s1617", "yolcu"):        # motorcycle that carried the child
            m = o[o.arac_grubu.eq("Motosiklet/moped")]
            r.update(moto_kz_moped_pct=pct(m.moto_sinif.eq("Moped")), tescilsiz_pct=pct(m.tescil.eq("Tescilsiz Araç")),
                     sigortasiz_pct=pct(m.sigorta.eq("Yok")), ehliyetsiz_pct=pct(m.belge.eq("Yok")))
        if rg == "yolcu":
            m = o[o.arac_grubu.eq("Motosiklet/moped")]
            g = pd.cut(m.surucu_yas, [-1, 17, 24, 64, 120], labels=["lt18", "18_24", "25_64", "65p"]).astype(str)
            for gg in ["lt18", "18_24", "25_64", "65p"]:
                r[f"tasiyan_{gg}_pct"] = pct(g.eq(gg))
            r["moto_yolcu_n"] = len(m)
        sat.append(r)
    t = pd.DataFrame(sat)
    write_table(t, "jk_olum_profil")
    for _, r in t.iterrows():
        for c_, v in r.items():
            if c_ != "rol" and pd.notna(v):
                S[f"jk_op_{r.rol}_{c_.replace('-', '_')}"] = v
    # share of riders among all child deaths
    o = c[c.olu]
    S["jk_olu_surucu_pct"] = pct(o.rg.isin(["s16alti", "s1617"]))
    S["jk_olu_yolcu_pct"] = pct(o.rg.eq("yolcu"))
    S["jk_olu_yaya_pct"] = pct(o.rg.eq("yaya"))
    S["jk_olu_1517_pct"] = pct(o.yas.ge(15))
    lg.add(t.round(1).T.to_string())


def iller(k, lg):
    """Casualty rate by province, 2015-2019 and 2023-2025."""
    c = k[(k.yas < 18)]
    n = cocuk_nufus(["il_kodu"]).reset_index()
    n["donem"] = DONEM(n.yil)
    sat = []
    for dn in ["2015-19", "2023-25"]:
        z = c[c.donem.eq(dn)].groupby("il_kodu").agg(kazazede=("olu", "size"), olu=("olu", "sum"))
        p = n[n.donem.eq(dn)].groupby("il_kodu").nufus.sum()
        yil = 5 if dn == "2015-19" else 3
        z = z.reindex(p.index, fill_value=0).join(p)
        z["hiz_100k"] = 1e5 * z.kazazede / z.nufus
        z["kazazede_yillik"] = z.kazazede / yil
        z["donem"] = dn
        sat.append(z.reset_index())
    t = pd.concat(sat)
    w = t.pivot(index="il_kodu", columns="donem", values=["kazazede_yillik", "olu", "hiz_100k", "nufus"])
    w.columns = [f"{a}_{b.replace('-', '_')}" for a, b in w.columns]
    w["kat"] = w.hiz_100k_2023_25 / w.hiz_100k_2015_19
    w = w.reset_index()
    w["il_adi"] = w.il_kodu.map(IL_ADI)
    write_table(w, "jk_il")
    q = w.kat.quantile([.25, .5, .75])
    S.update(jk_il_kat_medyan=q[.5], jk_il_kat_q1=q[.25], jk_il_kat_q3=q[.75], jk_il_kat_min=w.kat.min(),
             jk_il_kat_max=w.kat.max(), jk_il_kat_gt2_n=(w.kat > 2).sum(), jk_il_kat_gt1_n=(w.kat > 1).sum(),
             jk_il_n=len(w))
    h = w.hiz_100k_2023_25
    S.update(jk_il_hiz2325_medyan=h.median(), jk_il_hiz2325_q1=h.quantile(.25), jk_il_hiz2325_q3=h.quantile(.75),
             jk_il_hiz2325_min=h.min(), jk_il_hiz2325_max=h.max(),
             jk_il_hiz1519_medyan=w.hiz_100k_2015_19.median())
    lg.add(w.sort_values("hiz_100k_2023_25", ascending=False).head(10).round(1).to_string(index=False))
    lg.add(f"il: kontrol, 2023-25 toplam {w.kazazede_yillik_2023_25.sum() * 3:.0f}")


def zamanlama(k, lg):
    """Season, weekend, hour, and darkness by role; reference: riders aged 25-54 years."""
    g = k[k.saat.notna() & k.donem.isin(["2015-19", "2023-25"])].copy()
    g = g[(g.yas < 18) | (g.rg.eq("yetiskin_surucu") & g.yas.between(25, 54))]
    g.loc[g.rg.eq("yetiskin_surucu"), "rg"] = "ref_2554"
    g = g[g.rg.isin(["s16alti", "s1617", "yolcu", "yaya", "ref_2554"])]
    ay = pd.to_datetime(g.tarih).dt.month
    hs = pd.to_datetime(g.tarih).dt.dayofweek >= 5
    g["yaz"] = ay.between(6, 8)
    g["hafta_sonu"] = hs
    g["dilim"] = pd.cut(g.saat, [-1, 6, 9, 14, 18, 23], labels=["00_06", "07_09", "10_14", "15_18", "19_23"]).astype(str)
    sat = []
    for (rg, dn), z in g.groupby(["rg", "donem"]):
        r = dict(rol=rg, donem=dn, n=len(z), okul_donemi_pct=pct(z.okul_donemi.fillna(False)), yaz_pct=pct(z.yaz),
                 hafta_sonu_pct=pct(z.hafta_sonu), karanlik_pct=pct(z.karanlik.fillna(False)))
        for d in ["00_06", "07_09", "10_14", "15_18", "19_23"]:
            r[f"saat_{d}_pct"] = pct(z.dilim.eq(d))
        sat.append(r)
    t = pd.DataFrame(sat)
    write_table(t, "jk_zaman")
    for _, r in t.iterrows():
        for c_ in t.columns[2:]:
            S[f"jk_z_{r.rol}_{r.donem.replace('-', '_')}_{c_}"] = r[c_]
    c = g[g.rg.ne("ref_2554") & g.donem.eq("2023-25")]
    m = pd.to_datetime(c.tarih).dt.month.value_counts(normalize=True).sort_index() * 100
    S.update(jk_ay_max=m.idxmax(), jk_ay_max_pct=m.max(), jk_ay_min=m.idxmin(), jk_ay_min_pct=m.min())
    lg.add(t.round(1).to_string(index=False))


def arac_ehliyet(k, lg):
    """Vehicle and license of injured or killed riders by age group."""
    s = k[k.rol.eq("Sürücü") & k.arac_grubu.eq("Motosiklet/moped") & k.donem.isin(["2015-19", "2023-25"])].copy()
    s["g"] = pd.cut(s.yas, [-1, 15, 17, 24, 54], labels=["lt16", "16_17", "18_24", "25_54"]).astype(str)
    s = s[s.g.ne("nan")]
    t = (s.groupby(["g", "donem"]).agg(n=("yil", "size"), moped_pct=("moto_sinif", lambda x: pct(x.eq("Moped"))),
                                        tescilsiz_pct=("tescil", lambda x: pct(x.eq("Tescilsiz Araç"))),
                                        sigortasiz_pct=("sigorta", lambda x: pct(x.eq("Yok"))),
                                        ehliyetsiz_pct=("belge", lambda x: pct(x.eq("Yok"))),
                                        ehliyet_bilinmiyor_pct=("belge", lambda x: pct(~x.isin(["Var", "Yok"]))),
                                        ticari_pct=("kullanim_amaci", lambda x: pct(x.eq("Ticari")))).reset_index())
    write_table(t, "jk_arac")
    for _, r in t.iterrows():
        for c_ in t.columns[2:]:
            S[f"jk_a_{r.g}_{r.donem.replace('-', '_')}_{c_}"] = r[c_]
    lg.add(t.round(1).to_string(index=False))


def rol_hizi(k, lg):
    """Yearly casualties per 100,000 children by role."""
    c = k[k.yas < 18].copy()
    c.loc[c.rg.eq("yetiskin_surucu"), "rg"] = "diger"
    n = cocuk_nufus()
    t = c.groupby(["yil", "rg"]).size().unstack(fill_value=0)
    t = t.div(n.reindex(t.index), axis=0) * 1e5
    t = t.reset_index()
    write_table(t, "jk_rol_hiz")
    i = t.set_index("yil")
    for rg in ["s16alti", "s1617", "yolcu", "yaya"]:
        S[f"jk_rh_{rg}_1519"] = i.loc[2015:2019, rg].mean()
        S[f"jk_rh_{rg}_2025"] = i.loc[2025, rg]
        S[f"jk_rh_{rg}_kat"] = i.loc[2025, rg] / i.loc[2015:2019, rg].mean()
    lg.add(t.round(1).to_string(index=False))


def saat(k, lg):
    """Distribution of casualties by hour of the crash, 2023-2025."""
    g = k[k.saat.notna() & k.donem.eq("2023-25")].copy()
    g = g[(g.yas < 18) | (g.rg.eq("yetiskin_surucu") & g.yas.between(25, 54))]
    g.loc[g.rg.eq("yetiskin_surucu"), "rg"] = "ref_2554"
    g = g[g.rg.isin(["s16alti", "s1617", "yolcu", "yaya", "ref_2554"])]
    g["saat"] = g.saat.astype(int).clip(0, 23)
    t = (pd.crosstab(g.saat, g.rg, normalize="columns") * 100).reset_index()
    write_table(t, "jk_saat")
    i = t.set_index("saat")
    for rg in ["s16alti", "s1617", "yolcu", "yaya", "ref_2554"]:
        S[f"jk_saat_tepe_{rg}"] = i[rg].idxmax()
    lg.add(t.round(1).to_string(index=False))


def hiz_orani(n, p, d1, d0):
    """Ratio of period rates with overdispersion-scaled 95% CI (t distribution)."""
    y0, q0 = n.loc[d0[0]:d0[1]], p.loc[d0[0]:d0[1]]
    mu = q0 * y0.sum() / q0.sum()
    phi = max(1.0, float(((y0 - mu) ** 2 / mu).sum() / max(len(y0) - 1, 1)))
    c1, c0 = n.loc[d1[0]:d1[1]].sum(), y0.sum()
    rr = (c1 / p.loc[d1[0]:d1[1]].sum()) / (c0 / q0.sum())
    se = np.sqrt(phi * (1 / c1 + 1 / c0))
    q = stats.t.ppf(0.975, max(len(y0) - 1, 1))
    return dict(taban=f"{d0[0]}-{d0[1]}", donem=f"{d1[0]}-{d1[1]}", rr=rr, alt=rr * np.exp(-q * se),
                ust=rr * np.exp(q * se), phi=phi, c1=c1, c0=c0)


def ehliyet_olum_yeri(k, lg):
    """License status by period, place of death, death rate ratios by baseline, provinces with more casualties, and Table 1 role rows."""
    c = k[k.yas < 18].copy()
    # license status by period, riders
    s = c[c.rg.isin(["s16alti", "s1617"]) & c.donem.ne("2013-14")].copy()
    s["ehliyet"] = np.select([s.belge.eq("Var"), s.belge.eq("Yok")], ["var", "yok"], "bilinmiyor")
    t = (s.groupby(["rg", "donem", "ehliyet"]).agg(kazazede=("olu", "size"), olu=("olu", "sum")).reset_index())
    yil = {"2015-19": 5, "2020-22": 3, "2023-25": 3}
    t["kazazede_yillik"] = t.kazazede / t.donem.map(yil); t["olu_yillik"] = t.olu / t.donem.map(yil)
    write_table(t, "jk_ehliyet_donem")
    for _, r in t.iterrows():
        on = f"jk_eh_{r.rg}_{r.donem.replace('-', '_')}_{r.ehliyet}"
        S[on + "_kz"] = r.kazazede; S[on + "_olu"] = r.olu; S[on + "_cfr"] = 100 * r.olu / max(r.kazazede, 1)
        S[on + "_kz_yillik"] = r.kazazede_yillik; S[on + "_olu_yillik"] = r.olu_yillik
    for rg in ["s1617", "s16alti"]:
        for dn in ["2015-19", "2023-25"]:
            z = t[t.rg.eq(rg) & t.donem.eq(dn)]
            bil = z[z.ehliyet.ne("bilinmiyor")]
            S[f"jk_eh_{rg}_{dn.replace('-', '_')}_olu_yok_pct"] = 100 * bil[bil.ehliyet.eq("yok")].olu.sum() / max(bil.olu.sum(), 1)
            S[f"jk_eh_{rg}_{dn.replace('-', '_')}_kz_yok_pct"] = 100 * bil[bil.ehliyet.eq("yok")].kazazede.sum() / bil.kazazede.sum()
    for dn in ["2015-19", "2023-25"]:
        z = t[t.donem.eq(dn) & t.ehliyet.eq("yok")]
        S[f"jk_eh_yok_toplam_{dn.replace('-', '_')}"] = z.kazazede_yillik.sum()
        v, y_ = t[t.rg.eq("s1617") & t.donem.eq(dn) & t.ehliyet.eq("var")].iloc[0], t[t.rg.eq("s1617") & t.donem.eq(dn) & t.ehliyet.eq("yok")].iloc[0]
        S[f"jk_eh_cfr_oran_{dn.replace('-', '_')}"] = (y_.olu / y_.kazazede) / (v.olu / v.kazazede)
    S["jk_eh_yok_toplam_kat"] = S["jk_eh_yok_toplam_2023_25"] / S["jk_eh_yok_toplam_2015_19"]
    S["jk_eh_s16alti_kat"] = (t[t.rg.eq("s16alti") & t.donem.eq("2023-25") & t.ehliyet.eq("yok")].kazazede_yillik.iloc[0] /
                              t[t.rg.eq("s16alti") & t.donem.eq("2015-19") & t.ehliyet.eq("yok")].kazazede_yillik.iloc[0])
    S["jk_eh_s1617_yok_kat"] = (t[t.rg.eq("s1617") & t.donem.eq("2023-25") & t.ehliyet.eq("yok")].kazazede_yillik.iloc[0] /
                                t[t.rg.eq("s1617") & t.donem.eq("2015-19") & t.ehliyet.eq("yok")].kazazede_yillik.iloc[0])
    # share of licensed riders in the 2019-2025 increase, ages 16-17 years
    y = s[s.rg.eq("s1617")].groupby(["yil", "ehliyet"]).size().unstack(fill_value=0)
    S.update(jk_eh_1617_var_2019=y.loc[2019, "var"], jk_eh_1617_var_2025=y.loc[2025, "var"],
             jk_eh_1617_yok_2019=y.loc[2019, "yok"], jk_eh_1617_yok_2025=y.loc[2025, "yok"],
             jk_eh_1617_artis_var_pct=100 * (y.loc[2025, "var"] - y.loc[2019, "var"]) /
             ((y.loc[2025] - y.loc[2019])[["var", "yok"]].sum()))
    lg.add(t.round(1).to_string(index=False))
    # place of death by year
    o = c[c.olu & c.yil.ge(2015)]
    yeri = np.select([o.olu_kaza_yeri.fillna(0).gt(0), o.olu_hastane.fillna(0).gt(0)], ["olay_yeri", "saglik_kurulusu"], "bilinmiyor")
    ty = pd.crosstab(o.yil, yeri).reset_index()
    for col in ["olay_yeri", "saglik_kurulusu", "bilinmiyor"]:
        if col not in ty: ty[col] = 0
    ty["toplam"] = ty[["olay_yeri", "saglik_kurulusu", "bilinmiyor"]].sum(axis=1)
    ty["olay_yeri_pct"] = 100 * ty.olay_yeri / ty.toplam
    write_table(ty, "jk_olum_yeri")
    i = ty.set_index("yil")
    for dn, (a, b) in {"1519": (2015, 2019), "2022": (2020, 2022), "2325": (2023, 2025)}.items():
        z = i.loc[a:b]
        S[f"jk_oy_olay_yillik_{dn}"] = z.olay_yeri.sum() / (b - a + 1)
        S[f"jk_oy_saglik_yillik_{dn}"] = z.saglik_kurulusu.sum() / (b - a + 1)
        S[f"jk_oy_olay_pct_{dn}"] = 100 * z.olay_yeri.sum() / z.toplam.sum()
    S["jk_oy_bilinmiyor_n"] = int(ty.bilinmiyor.sum())
    lg.add(ty.to_string(index=False))
    # death rate ratio by baseline
    n = cocuk_nufus()
    olu = c[c.olu].groupby("yil").size().reindex(range(2015, 2026), fill_value=0)
    sat = [hiz_orani(olu, n, (2023, 2025), d0) for d0 in [(2015, 2019), (2015, 2017), (2018, 2019)]]
    sat += [hiz_orani(olu, n, (2020, 2025), (2015, 2019)), hiz_orani(olu, n, (2025, 2025), (2015, 2019)),
            hiz_orani(olu, n, (2024, 2025), (2015, 2019))]
    # deaths at the scene (independent of the linkage with health records)
    oy = i.olay_yeri.reindex(range(2015, 2026), fill_value=0)
    sat.append(dict(hiz_orani(oy, n, (2023, 2025), (2015, 2019)), taban="2015-2019, deaths at the scene"))
    tb = pd.DataFrame(sat)
    write_table(tb, "jk_olu_taban")
    for _, r in tb.iterrows():
        on = f"jk_rr_olu_{r.donem.replace('-', '_')}_t{r.taban[:9].replace('-', '_')}" + ("_olay" if "scene" in r.taban else "")
        S[on] = r.rr; S[on + "_alt"] = r.alt; S[on + "_ust"] = r.ust
    lg.add(tb.round(2).to_string(index=False))
    # provinces with more casualties
    il = pd.read_csv(TABLES / "t_jk_il.csv")
    S.update(jk_il_sayi_artan_n=int((il.kazazede_yillik_2023_25 > il.kazazede_yillik_2015_19).sum()),
             jk_il_sayi_2x_n=int((il.kazazede_yillik_2023_25 > 2 * il.kazazede_yillik_2015_19).sum()),
             jk_il_kucuk_n=int((il.kazazede_yillik_2023_25 < 10).sum()))
    lg.add("lowest / highest rate (2023-2025): " + il.sort_values("hiz_100k_2023_25").il_adi.iloc[0] + " / "
           + il.sort_values("hiz_100k_2023_25").il_adi.iloc[-1])
    # role rows of Table 1, with motorcycle passengers and other passengers separately
    c["rol2"] = np.select([c.rg.eq("s16alti"), c.rg.eq("s1617"), c.rg.eq("yolcu") & c.arac_grubu.eq("Motosiklet/moped"),
                           c.rg.eq("yolcu"), c.rg.eq("yaya")], ["s16alti", "s1617", "moto_yolcu", "diger_yolcu", "yaya"], "diger")
    rows = []
    for rol in ["s16alti", "s1617", "moto_yolcu", "diger_yolcu", "yaya", "diger"]:
        z = c[c.rol2.eq(rol)]
        rows.append(dict(satir=rol, kz_2013_19=int(z.yil.le(2019).sum()), kz_2020_25=int(z.yil.ge(2020).sum()),
                         olu_2015_19=int((z.olu & z.yil.between(2015, 2019)).sum()), olu_2020_25=int((z.olu & z.yil.ge(2020)).sum())))
    t1 = pd.DataFrame(rows)
    for col in ["kz_2013_19", "kz_2020_25", "olu_2015_19", "olu_2020_25"]:
        t1[col + "_pct"] = 100 * t1[col] / t1[col].sum()
    write_table(t1, "jk_tablo1_rol")
    # girls among riders aged 16-17 years
    kz = c[c.rg.eq("s1617") & c.cinsiyet.eq("Kadin")].groupby("yil").size()
    S.update(jk_kiz_1617_1519=kz.loc[2015:2019].mean(), jk_kiz_1617_2025=kz.loc[2025],
             jk_kiz_1617_kat=kz.loc[2025] / kz.loc[2015:2019].mean())
    lg.add(t1.to_string(index=False))


def main():
    with log_block("20_clinical_description") as lg:
        k = kisiler()
        olum_profili(k, lg)
        iller(k, lg)
        zamanlama(k, lg)
        arac_ehliyet(k, lg)
        rol_hizi(k, lg)
        saat(k, lg)
        ehliyet_olum_yeri(k, lg)
        write_table(pd.DataFrame({"anahtar": list(S), "deger": list(S.values())}), "jk_sayilar")


if __name__ == "__main__":
    main()
