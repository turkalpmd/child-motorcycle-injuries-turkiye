"""Key outcomes with counts, person-years, rates, and rate ratios; fleet-based rates; age x role; province-level correlations.

Also draws Figure 3 (rate ratios, 2023-2025 vs 2015-2019) and eFigure 1 (rates by age group and role)."""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.config import EXTERNAL, FIGURES, TABLES
from motorx.io import log_block, read_layer, save_fig, write_table
from motorx.nufus import cocuk_nufus, toplam_nufus, yil_ortasi
from motorx.theme import ETIKET_PT, genislik_sabitle, makale_stili

S = {}
BANT = ["1", "2-4", "5-11", "12-17"]
YIL = range(2015, 2026)
D0, D1 = (2015, 2019), (2023, 2025)


def hiz_orani(n, p, d1=D1, d0=D0):
    """Ratio of period rates with overdispersion-scaled 95% CI (t distribution)."""
    y0, q0 = n.loc[d0[0]:d0[1]], p.loc[d0[0]:d0[1]]
    mu = q0 * y0.sum() / q0.sum()
    phi = max(1.0, float(((y0 - mu) ** 2 / mu).sum() / max(len(y0) - 1, 1)))
    c1, c0 = n.loc[d1[0]:d1[1]].sum(), y0.sum()
    p1, p0 = p.loc[d1[0]:d1[1]].sum(), q0.sum()
    rr = (c1 / p1) / (c0 / p0)
    se = np.sqrt(phi * (1 / max(c1, 1) + 1 / max(c0, 1)))
    q = stats.t.ppf(0.975, max(len(y0) - 1, 1))
    return dict(c0=c0, p0=p0, c1=c1, p1=p1, rr=rr, alt=rr * np.exp(-q * se), ust=rr * np.exp(q * se), phi=phi)


def kisiler():
    """Casualties aged 1-17 years in motorcycle-involved crashes with role, license status, and age group."""
    k = read_layer("kisi_feat", columns=["yil", "kaza_id", "arac_id", "il_kodu", "rol", "yas", "sonuc", "arac_grubu",
                                         "mod_kaza", "olu_kaza_yeri", "olu_hastane"])
    k = k[k.sonuc.isin(["Ölü", "Yaralı"]) & k.mod_kaza.eq("Motosiklet") & k.yas.between(1, 17)].copy()
    sur = k.rol.eq("Sürücü") & k.arac_grubu.eq("Motosiklet/moped")
    k["rg"] = np.select([sur & (k.yas < 16), sur, k.rol.eq("Yolcu"), k.rol.eq("Yaya")],
                        ["s16alti", "s1617", "yolcu", "yaya"], "diger")
    k["olu"] = k.sonuc.eq("Ölü")
    a = read_layer("arac_feat", columns=["yil", "kaza_id", "arac_id", "belge"])
    k = k.merge(a, on=["yil", "kaza_id", "arac_id"], how="left")
    k["yas_grubu"] = pd.cut(k.yas, [0, 1, 4, 11, 17], labels=BANT).astype(str)   # age 0 is recorded as missing
    return k


def park_hizi(k, lg):
    """Registered motorcycles (mid-year), and child casualties and deaths per registered motorcycle."""
    pi = pd.read_csv(EXTERNAL / "motosiklet_parki_il.csv")
    park = yil_ortasi(pi[pi.arac_turu.eq("motosiklet")].groupby("yil").adet.sum().astype(float))
    assert park.loc[2013:2025].notna().all()
    n = cocuk_nufus()
    kz = k.groupby("yil").size()
    olu = k[k.olu].groupby("yil").size()
    t = pd.DataFrame({"park": park, "cocuk_nufus": n, "kazazede": kz, "olu": olu}).loc[2013:2025]
    t["park_1000_cocuk"] = 1000 * t.park / t.cocuk_nufus
    t["kz_100k_cocuk"] = 1e5 * t.kazazede / t.cocuk_nufus
    t["kz_10k_park"] = 1e4 * t.kazazede / t.park
    t["olu_100k_park"] = 1e5 * t.olu / t.park
    t.loc[:2014, ["olu", "olu_100k_park"]] = np.nan
    write_table(t.reset_index(), "je_park")
    for ad, (a, b) in {"1519": D0, "2325": D1}.items():
        z = t.loc[a:b]
        S[f"je_park_{ad}"] = z.park.mean()
        S[f"je_park_1000c_{ad}"] = 1000 * z.park.sum() / z.cocuk_nufus.sum()
        S[f"je_kz_10k_park_{ad}"] = 1e4 * z.kazazede.sum() / z.park.sum()
        S[f"je_olu_100k_park_{ad}"] = 1e5 * z.olu.sum() / z.park.sum()
    S["je_park_kat"] = S["je_park_2325"] / S["je_park_1519"]
    S["je_park_1000c_kat"] = S["je_park_1000c_2325"] / S["je_park_1000c_1519"]
    for ad, seri in {"kz": kz, "olu": olu.reindex(YIL, fill_value=0)}.items():
        r = hiz_orani(seri, park)
        S[f"je_rr_{ad}_park"] = r["rr"]; S[f"je_rr_{ad}_park_alt"] = r["alt"]; S[f"je_rr_{ad}_park_ust"] = r["ust"]
    lg.add(t.round(2).to_string())
    return park, n


def temel_sonuclar(k, n, lg):
    """Events, person-years, rates, and rate ratios for casualties and deaths, overall and by subgroup."""
    yer = np.select([k.olu_kaza_yeri.fillna(0).gt(0), k.olu_hastane.fillna(0).gt(0)], ["olay", "saglik"], "bilinmiyor")
    grup = [("kz_tum", "Casualties", "All children", k.yas.gt(0), False),
            ("kz_s16alti", "Casualties", "Riders younger than 16 y", k.rg.eq("s16alti"), False),
            ("kz_s1617", "Casualties", "Riders aged 16-17 y", k.rg.eq("s1617"), False),
            ("kz_s1617_var", "Casualties", "Riders aged 16-17 y, licensed", k.rg.eq("s1617") & k.belge.eq("Var"), False),
            ("kz_s1617_yok", "Casualties", "Riders aged 16-17 y, no license", k.rg.eq("s1617") & k.belge.eq("Yok"), False),
            ("kz_yolcu", "Casualties", "Passengers, any vehicle", k.rg.eq("yolcu"), False),
            ("kz_yaya", "Casualties", "Pedestrians", k.rg.eq("yaya"), False),
            ("olu_tum", "Deaths", "All children", k.yas.gt(0), True),
            ("olu_olay", "Deaths", "At the scene", yer == "olay", True),
            ("olu_saglik", "Deaths", "Within 30 d in a health facility", yer == "saglik", True),
            ("olu_s16alti", "Deaths", "Riders younger than 16 y", k.rg.eq("s16alti"), True),
            ("olu_s1617_var", "Deaths", "Riders aged 16-17 y, licensed", k.rg.eq("s1617") & k.belge.eq("Var"), True),
            ("olu_s1617_yok", "Deaths", "Riders aged 16-17 y, no license", k.rg.eq("s1617") & k.belge.eq("Yok"), True),
            ("olu_yolcu", "Deaths", "Passengers, any vehicle", k.rg.eq("yolcu"), True),
            ("olu_yaya", "Deaths", "Pedestrians", k.rg.eq("yaya"), True),
            ("olu_lt16", "Deaths", "Aged 1-15 y, any role", k.yas.lt(16), True),
            ("olu_1617", "Deaths", "Aged 16-17 y, any role", k.yas.ge(16), True)]
    sat = []
    for anahtar, sonuc, ad, m, olum in grup:
        z = k[m & k.olu] if olum else k[m]
        seri = z.groupby("yil").size().reindex(YIL, fill_value=0)
        r = hiz_orani(seri, n)
        sat.append(dict(anahtar=anahtar, sonuc=sonuc, grup=ad, **r, hiz0=1e5 * r["c0"] / r["p0"], hiz1=1e5 * r["c1"] / r["p1"]))
        S[f"je_{anahtar}_rr"] = r["rr"]; S[f"je_{anahtar}_rr_alt"] = r["alt"]; S[f"je_{anahtar}_rr_ust"] = r["ust"]
        S[f"je_{anahtar}_yillik_1519"] = r["c0"] / 5; S[f"je_{anahtar}_yillik_2325"] = r["c1"] / 3
        S[f"je_{anahtar}_hiz_1519"] = 1e5 * r["c0"] / r["p0"]; S[f"je_{anahtar}_hiz_2325"] = 1e5 * r["c1"] / r["p1"]
    t = pd.DataFrame(sat)
    write_table(t, "je_temel")
    lg.add(t.drop(columns=["anahtar"]).round(2).to_string(index=False))


def bant_nufus():
    """Mid-year population by pediatric age group. Population is published in 5-year groups, so ages are assumed to be evenly distributed
    within a group: 1 = 1/5 of 0-4; 2-4 = 3/5 of 0-4; 5-11 = 5-9 + 2/5 of 10-14; 12-17 = 3/5 of 10-14 + 15-17."""
    n = cocuk_nufus(["yas_grubu"]).unstack("yas_grubu")      # 1-4 = 4/5 of 0-4
    d = pd.DataFrame({"1": n["1-4"] / 4, "2-4": 3 * n["1-4"] / 4, "5-11": n["5-9"] + 0.4 * n["10-14"],
                      "12-17": 0.6 * n["10-14"] + n["15-17"]})
    assert np.allclose(d.sum(axis=1), n.sum(axis=1))
    d.columns.name = "yas_grubu"
    return d.stack().swaplevel().sort_index().rename("nufus")


def yas_rol(k, lg):
    """Casualty rates by age group and role."""
    n = bant_nufus()
    k = k.assign(rol3=np.select([k.rg.isin(["s16alti", "s1617"]), k.rg.eq("yolcu"), k.rg.eq("yaya")],
                                ["surucu", "yolcu", "yaya"], "diger"))
    c = k[k.rol3.ne("diger")].groupby(["yas_grubu", "rol3", "yil"]).size().rename("n").reset_index()
    tam = pd.MultiIndex.from_product([BANT, ["surucu", "yolcu", "yaya"], range(2013, 2026)],
                                     names=["yas_grubu", "rol3", "yil"])
    c = c.set_index(["yas_grubu", "rol3", "yil"]).reindex(tam, fill_value=0).reset_index()
    c["nufus"] = [n.loc[(g, y)] for g, y in zip(c.yas_grubu, c.yil)]
    c["hiz_100k"] = 1e5 * c.n / c.nufus
    write_table(c, "je_yas_rol")
    sat = []
    for (g, r), z in c.groupby(["yas_grubu", "rol3"], sort=False):
        z = z.set_index("yil")
        h = hiz_orani(z.n, z.nufus)
        sat.append(dict(yas_grubu=g, rol=r, **h, hiz0=1e5 * h["c0"] / h["p0"], hiz1=1e5 * h["c1"] / h["p1"]))
        S[f"je_yr_{g.replace('-', '_')}_{r}_hiz1"] = 1e5 * h["c1"] / h["p1"]
        S[f"je_yr_{g.replace('-', '_')}_{r}_rr"] = h["rr"]
    d = pd.DataFrame(sat)
    write_table(d, "je_yas_rol_donem")
    # most frequent role in each age group
    for g, z in d.groupby("yas_grubu"):
        b = z.sort_values("c1").iloc[-1]
        S[f"je_yr_{g.replace('-', '_')}_ust_pay"] = 100 * b.c1 / z.c1.sum()
        lg.add(f"{g}: most frequent role in 2023-2025: {b.rol} ({100 * b.c1 / z.c1.sum():.0f}%)")
    lg.add(d.round(2).to_string(index=False))
    return c


def sekil_yas_rol(c):
    """eFigure 1."""
    makale_stili()
    renk = {"surucu": "#009E73", "yolcu": "#222222", "yaya": "#666666"}
    isaret = {"surucu": "o", "yolcu": "s", "yaya": "^"}
    ad = {"surucu": "Riders", "yolcu": "Passengers", "yaya": "Pedestrians"}
    fig, axs = plt.subplots(1, 4, figsize=(170 / 25.4, 55 / 25.4), sharex=True)
    for ax, g, e in zip(axs, BANT, "ABCD"):
        for r in ["surucu", "yolcu", "yaya"]:
            z = c[c.yas_grubu.eq(g) & c.rol3.eq(r)]
            if g in ("1", "2-4") and r == "surucu":
                continue                                    # riders aged 1-4 years: almost none (see the table)
            ax.plot(z.yil, z.hiz_100k, color=renk[r], marker=isaret[r], label=ad[r])
        ax.axvline(2019.5, color="#999999", lw=.6, ls=":")
        ax.set_ylim(0, None); ax.set_xticks([2013, 2017, 2021, 2025]); ax.set_xlabel("Year")
        ax.text(-0.22, 1.1, e, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")
        ax.text(0.04, 0.97, f"{g} y", transform=ax.transAxes, va="top")
    axs[0].set_ylabel("Casualties per 100,000 children\nin the age group")
    h, l = axs[3].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.08))
    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "efigure_1", dpi=600)
    fig.savefig(FIGURES / "efigure_1.pdf", bbox_inches="tight")
    plt.close(fig)


def sekil_ozet():
    """Figure 3: annual numbers and rate ratios for casualties and deaths."""
    from matplotlib.lines import Line2D
    tm = pd.read_csv(TABLES / "t_je_temel.csv").set_index("anahtar")
    park = lambda a: dict(rr=S[f"je_rr_{a}_park"], alt=S[f"je_rr_{a}_park_alt"], ust=S[f"je_rr_{a}_park_ust"],
                          c0=tm.c0[f"{a}_tum"], c1=tm.c1[f"{a}_tum"])
    makale_stili()
    g = lambda k: tm.loc[k]
    sat = [("Casualties", None), ("All children, per population", g("kz_tum")),
           ("All children, per registered motorcycle", park("kz")),
           ("Riders aged 16-17 y, licensed", g("kz_s1617_var")), ("Riders aged 16-17 y, no license", g("kz_s1617_yok")), ("Riders younger than 16 y", g("kz_s16alti")),
           ("Passengers", g("kz_yolcu")), ("Pedestrians", g("kz_yaya")),
           ("Deaths", None), ("All children, per population", g("olu_tum")),
           ("All children, per registered motorcycle", park("olu")),
           ("Riders aged 16-17 y, licensed", g("olu_s1617_var")), ("Riders aged 16-17 y, no license", g("olu_s1617_yok")),
           ("Riders younger than 16 y", g("olu_s16alti")), ("Passengers", g("olu_yolcu")), ("Pedestrians", g("olu_yaya")),
           ("At the scene", g("olu_olay")), ("Within 30 d in a health facility", g("olu_saglik"))]
    fig = plt.figure(figsize=(170 / 25.4, 108 / 25.4)); n = len(sat)
    z = fig.add_axes([0, .115, 1, .80]); z.set(xlim=(0, 1), ylim=(-.6, n - .4)); z.axis("off")
    ax = fig.add_axes([.52, .115, .29, .80]); ax.patch.set_alpha(0)
    X0, X1, XR = .415, .5, .995
    kw = dict(va="center", fontsize=ETIKET_PT)
    ust = dict(va="bottom", fontsize=ETIKET_PT, fontweight="bold")
    z.text((X0 + X1) / 2 - .02, n + .35, "No. per year", ha="center", **ust)
    z.text(X0, n - .45, "2015-2019", ha="right", **ust); z.text(X1, n - .45, "2023-2025", ha="right", **ust)
    z.text(XR, n - .45, "Rate ratio (95% CI)", ha="right", **ust)
    j = 0
    for i, (ad, r) in enumerate(sat):
        y = n - 1 - i
        if r is None:
            renk, olum, j = ("#0072B2", False, 0) if ad == "Casualties" else ("#D55E00", True, 0)
            z.text(.008, y, ad, va="center", fontsize=7.5, fontweight="bold", color=renk); continue
        if j % 2 == 0: z.axhspan(y - .5, y + .5, color="#F5F5F5", lw=0)
        j += 1
        park = "motorcycle" in ad and "registered" in ad
        z.text(.024, y, ad, **kw)
        f = "{:.1f}" if olum else "{:,.0f}"
        z.text(X0, y, f.format(r["c0"] / 5), ha="right", **kw); z.text(X1, y, f.format(r["c1"] / 3), ha="right", **kw)
        z.text(XR, y, f"{r['rr']:.2f} ({r['alt']:.2f}-{r['ust']:.2f})", ha="right", **kw)
        ax.plot([r["alt"], r["ust"]], [y, y], color=renk, lw=1.2)
        ax.plot(r["rr"], y, "s" if park else "o", color=renk, ms=4, mfc="white" if park else renk)
    ax.axvline(1, color="#666666", lw=.6, ls="--", zorder=0)
    ax.set_xscale("log", base=2); ax.set(xlim=(.35, 26), ylim=(-.6, n - .4)); t = [.5, 1, 2, 4, 8, 16]
    ax.set_xticks(t); ax.set_xticklabels([f"{x:g}" for x in t]); ax.minorticks_off(); ax.set_yticks([])
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.set_xlabel("Rate ratio, 2023-2025 vs 2015-2019 (log scale)")
    fig.legend(handles=[Line2D([], [], ls="", marker="o", color="#666666", ms=4, label="Per child population"),
                        Line2D([], [], ls="", marker="s", color="#666666", mfc="white", ms=4, label="Per registered motorcycle")],
               loc="lower left", bbox_to_anchor=(.0, .01), ncol=2, frameon=False, handletextpad=.2, columnspacing=1.2)
    genislik_sabitle(fig, 170.5)
    save_fig(fig, "figure_3", dpi=600)
    fig.savefig(FIGURES / "figure_3.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "figure_3.tiff", bbox_inches="tight", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def il_iliskileri(lg):
    """Spearman correlations across the 81 provinces with registered motorcycles and income per person."""
    il = pd.read_csv(TABLES / "t_jk_il.csv").set_index("il_kodu")
    p = pd.read_csv(EXTERNAL / "motosiklet_parki_il.csv")
    park = yil_ortasi(p[p.arac_turu.eq("motosiklet")].set_index(["il_kodu", "yil"]).adet.astype(float))
    nuf = toplam_nufus(["il_kodu"])
    oran = lambda a, b: (park.unstack("yil").loc[:, a:b].sum(axis=1) / nuf.unstack("yil").loc[:, a:b].sum(axis=1)) * 1000
    d = il[["il_adi", "hiz_100k_2015_19", "hiz_100k_2023_25", "kat"]].copy()
    d["park_1000_2015_19"], d["park_1000_2023_25"] = oran(*D0), oran(*D1)
    d["park_kat"] = d.park_1000_2023_25 / d.park_1000_2015_19
    d = d.join(pd.read_csv(TABLES / "t_il_gelir.csv").set_index("il_kodu").log_gelir)
    assert len(d) == 81 and d.notna().all().all()
    write_table(d.reset_index(), "je_il")
    for ad, x, y in [("duzey_park", d.park_1000_2023_25, d.hiz_100k_2023_25), ("degisim_park", d.park_kat, d.kat),
                     ("duzey_gelir", d.log_gelir, d.hiz_100k_2023_25), ("degisim_gelir", d.log_gelir, d.kat)]:
        r = stats.spearmanr(x, y)
        S[f"je_il_rho_{ad}"] = r.statistic; S[f"je_il_p_{ad}"] = r.pvalue
        lg.add(f"Spearman {ad}: rho = {r.statistic:.2f}, p = {r.pvalue:.4f}")
    S["je_il_park_kat_medyan"] = d.park_kat.median()


def iki_yonlu_p():
    """Two-sided P values for the observed vs expected analyses."""
    m = pd.read_csv(TABLES / "t_gozlenen_beklenen.csv").set_index("sonuc")
    for h in ["P3a", "P3b"]:
        S[f"je_{h}_p_iki"] = m.loc[h, "p_iki_yonlu"]


def main():
    with log_block("23_key_outcomes") as lg:
        k = kisiler()
        park, n = park_hizi(k, lg)
        temel_sonuclar(k, n, lg)
        sekil_yas_rol(yas_rol(k, lg))
        il_iliskileri(lg)
        iki_yonlu_p()
        sekil_ozet()
        write_table(pd.DataFrame({"anahtar": list(S), "deger": list(S.values())}), "je_sayilar")
        for a, v in S.items():
            lg.add(f"{a} = {v:.4g}")


if __name__ == "__main__":
    main()
