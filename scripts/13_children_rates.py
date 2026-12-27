"""Child casualties and deaths by age, sex, and role (Table 1), and rates per 100,000 children by age group and year.

Roles in motorcycle-involved crashes: riders younger than 16 years (s16alti), riders aged 16-17 years (s1617), passengers
(yolcu), pedestrians (yaya), and other (diger)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.io import log_block, read_layer, write_table
from motorx.nufus import cocuk_nufus

S = {}
ROL = {"s16alti": "Sürücü <16", "s1617": "Sürücü 16-17", "yolcu": "Motosiklette yolcu", "yaya": "Yaya",
       "diger": "Diğer"}
YASG = [("0-4", 0, 4), ("5-9", 5, 9), ("10-14", 10, 14), ("15-17", 15, 17)]


def cocuklar():
    """Casualties aged 1-17 years with role, age group, and period."""
    k = read_layer("kisi_feat", columns=["yil", "ay_donem", "kaza_id", "rol", "yas", "sonuc", "arac_grubu",
                                         "cinsiyet"])
    kf = read_layer("kaza_feat", columns=["yil", "kaza_id", "mod_kaza"])
    k = k.merge(kf, on=["yil", "kaza_id"])
    c = k[k.sonuc.isin(["Ölü", "Yaralı"]) & (k.yas < 18)].copy()
    moto = c.arac_grubu.eq("Motosiklet/moped")
    c["rol_grubu"] = np.select(
        [(c.rol == "Sürücü") & moto & (c.yas < 16), (c.rol == "Sürücü") & moto, (c.rol == "Yolcu") & moto,
         c.rol == "Yaya"], ["s16alti", "s1617", "yolcu", "yaya"], "diger")
    c["yas_grubu"] = pd.cut(c.yas, [-1, 4, 9, 14, 17], labels=[g for g, _, _ in YASG]).astype(str)
    c["donem"] = np.where(c.yil <= 2019, "2013-19", "2020-25")
    c["olu"] = c.sonuc.eq("Ölü")
    return c


def tablo1(c):
    """Table 1: casualties and deaths by age, sex, and role."""
    m = c[c.mod_kaza.eq("Motosiklet")]
    n = c[c.mod_kaza.eq("Diğer")]
    kol = {"kz_2013_19": (m.donem == "2013-19"), "kz_2020_25": (m.donem == "2020-25"),
           "olu_2015_19": m.olu & m.yil.between(2015, 2019), "olu_2020_25": m.olu & (m.yil >= 2020)}
    sat = [("Toplam", "toplam", lambda d: pd.Series(True, index=d.index))]
    sat += [("Yaş", g, (lambda g: lambda d: d.yas_grubu == g)(g)) for g, _, _ in YASG]
    sat += [("Cinsiyet", "Erkek", lambda d: d.cinsiyet == "Erkek"), ("Cinsiyet", "Kadin", lambda d: d.cinsiyet == "Kadin")]
    sat += [("Rol", r, (lambda r: lambda d: d.rol_grubu == r)(r)) for r in ROL]
    out = []
    for grup, ad, f in sat:
        x = dict(grup=grup, satir=ad)
        for k, w in kol.items():
            d = m[w]
            x[k] = int(f(d).sum()); x[f"{k}_pct"] = 100 * f(d).mean()
        out.append(x)
    out.append(dict(grup="Karşılaştırma", satir="motosikletsiz", kz_2013_19=int((n.donem == "2013-19").sum()),
                    kz_2020_25=int((n.donem == "2020-25").sum()),
                    olu_2015_19=int((n.olu & n.yil.between(2015, 2019)).sum()), olu_2020_25=int((n.olu & (n.yil >= 2020)).sum())))
    t = pd.DataFrame(out)
    write_table(t.round(4), "jp_tablo1")
    for _, r in t.iterrows():
        for k in kol:
            S[f"jp_t1_{r.satir}_{k}"] = r[k]
    return t


def nufus_hizi(c):
    """Casualties and deaths per population by age group and year."""
    nuf = cocuk_nufus(["yas_grubu"], etiket_0_4="0-4").unstack("yas_grubu")
    m = c[c.mod_kaza.eq("Motosiklet")]
    n = c[c.mod_kaza.eq("Diğer")]
    sat = []
    for y in range(2013, 2026):
        for g, _, _ in YASG + [("<18", 0, 17)]:
            pop = nuf.loc[y].sum() if g == "<18" else nuf.loc[y, g]
            sm_ = (m.yil == y) & ((m.yas_grubu == g) if g != "<18" else True)
            sn = (n.yil == y) & ((n.yas_grubu == g) if g != "<18" else True)
            sat.append(dict(yil=y, yas_grubu=g, nufus=pop, moto=int(sm_.sum()), diger=int(sn.sum()),
                            moto_100k=1e5 * sm_.sum() / pop, diger_100k=1e5 * sn.sum() / pop,
                            moto_olu_1m=1e6 * (sm_ & m.olu).sum() / pop if y >= 2015 else np.nan))
    t = pd.DataFrame(sat)
    write_table(t.round(3), "jp_oran")
    for g, _, _ in YASG + [("<18", 0, 17)]:
        a = t[t.yas_grubu == g].set_index("yil")
        k = g.replace("<", "lt").replace("-", "_")
        S[f"jp_hiz_{k}_1519"] = a.loc[2015:2019, "moto_100k"].mean()
        S[f"jp_hiz_{k}_2025"] = a.loc[2025, "moto_100k"]
        S[f"jp_hiz_{k}_kat"] = a.loc[2025, "moto_100k"] / a.loc[2015:2019, "moto_100k"].mean()
        S[f"jp_hizd_{k}_1519"] = a.loc[2015:2019, "diger_100k"].mean()
        S[f"jp_hizd_{k}_2025"] = a.loc[2025, "diger_100k"]
        S[f"jp_olu1m_{k}_1519"] = a.loc[2015:2019, "moto_olu_1m"].mean()
        S[f"jp_olu1m_{k}_2025"] = a.loc[2025, "moto_olu_1m"]
    S["jp_cocuk_nufus_2025"] = nuf.loc[2025].sum()


def yolcu_yas(c):
    """Age distribution of child motorcycle passengers."""
    y = c[c.mod_kaza.eq("Motosiklet") & c.rol_grubu.eq("yolcu")]
    y = y.assign(yg=pd.cut(y.yas, [-1, 6, 11, 17], labels=["0_6", "7_11", "12_17"]).astype(str))
    for dn, w in [("1319", y.yil <= 2019), ("2025d", y.yil >= 2020), ("2025", y.yil == 2025)]:
        d = y[w]
        for g in ("0_6", "7_11", "12_17"):
            S[f"jp_yolcu_{g}_{dn}"] = (d.yg == g).sum()
            S[f"jp_yolcu_{g}_{dn}_pct"] = 100 * (d.yg == g).mean()


def ozet_ek(c):
    """Totals, median age, and sex."""
    m = c[c.mod_kaza.eq("Motosiklet")]
    S["jp_t1_toplam_kz_tum"] = len(m)
    S["jp_t1_toplam_olu_tum"] = (m.olu & (m.yil >= 2015)).sum()
    S["jp_yas_medyan"], S["jp_yas_q1"], S["jp_yas_q3"] = m.yas.median(), m.yas.quantile(.25), m.yas.quantile(.75)
    S["jp_erkek_pct_tum"] = 100 * m.cinsiyet.eq("Erkek").mean()


def main():
    with log_block("13_children_rates") as lg:
        c = cocuklar()
        t = tablo1(c)
        lg.add(t[["satir", "kz_2013_19", "kz_2020_25", "olu_2015_19", "olu_2020_25"]].to_string(index=False))
        nufus_hizi(c)
        yolcu_yas(c)
        ozet_ek(c)
        out = pd.DataFrame({"anahtar": list(S), "deger": [float(v) for v in S.values()]})
        write_table(out, "jp_sayilar")
        lg.add(f"{len(out)} numbers")


if __name__ == "__main__":
    main()
