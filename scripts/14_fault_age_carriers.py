"""Fault by age (total and adjusted effects), age of the rider carrying child passengers, and yearly case fatality.

The total effect of age leaves out license status and alcohol, which lie on the path from age to fault."""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx import fault as q
from motorx.config import TABLES
from motorx.io import log_block, read_layer, write_table

S = {}


def cocuk():
    """Child casualties with their role."""
    k = read_layer("kisi_feat", columns=["yil", "ay_donem", "kaza_id", "arac_id", "rol", "yas", "sonuc", "arac_grubu",
                                         "mod_kaza", "agir_hasar"])
    c = k[k.sonuc.isin(["Ölü", "Yaralı"]) & (k.yas < 18) & k.mod_kaza.isin(["Motosiklet", "Diğer"])].copy()
    moto = c.arac_grubu.eq("Motosiklet/moped")
    c["rg"] = np.select(
        [(c.rol == "Sürücü") & moto & (c.yas < 16), (c.rol == "Sürücü") & moto, (c.rol == "Yolcu") & moto,
         c.rol == "Yaya", c.arac_grubu.eq("Otomobil"), c.arac_grubu.eq("Bisiklet")],
        ["s16alti", "s1617", "yolcu", "yaya", "oto_ici", "bisiklet"], "diger_arac")
    c["olu"] = c.sonuc.eq("Ölü")
    return c


def olgu_olum(c):
    """Yearly case fatality among children in motorcycle-involved crashes."""
    y = c[(c.mod_kaza == "Motosiklet") & (c.yil >= 2015)].groupby("yil").olu.agg(["sum", "size"])
    y["olgu_olum_pct"] = 100 * y["sum"] / y["size"]
    write_table(y.reset_index(), "hj_olgu_olum")


def gecis_1517():
    """Ages 15-17 years: first year in which the motorcycle-involved rate exceeded the rate in other crashes."""
    o = pd.read_csv(TABLES / "t_jp_oran.csv")
    a = o[o.yas_grubu == "15-17"].set_index("yil")
    ust = a[a.moto_100k > a.diger_100k].index
    S["hj_1517_moto_gecti_yil"] = int(ust.min()) if len(ust) else np.nan
    S["hj_1517_moto_2025"], S["hj_1517_diger_2025"] = a.loc[2025, "moto_100k"], a.loc[2025, "diger_100k"]


def kusur_toplam():
    """OR of being at fault by age for riders and car drivers (reference 35-54 years)."""
    c = read_layer("cift")
    d = c[c["uygun_F1"]].sort_values(["yil", "kaza_id", "arac_id"])
    X = q.ozellik(d)
    out = []
    for model, dus in [("toplam (belge, alkol ayarsız)", ("belge", "alkol")), ("belge ve alkol ayarlı", ())]:
        Xm = X[[k for k in X.columns if not k.startswith(dus)]] if dus else X
        A, B = Xm.iloc[0::2].to_numpy(), Xm.iloc[1::2].to_numpy()
        y = d["kusurlu_F1"].iloc[0::2].to_numpy().astype(float)
        Z = pd.DataFrame(A - B, columns=Xm.columns)
        r = sm.Logit(y, Z[Z.columns[(Z != 0).any()]]).fit(disp=0, maxiter=200)
        for g in q.YASG:
            mo = q.kontrast(r, {f"yas[{g}]": 1, f"moto×yas[{g}]": 1})
            ot = q.kontrast(r, {f"yas[{g}]": 1})
            out.append(dict(model=model, yas=g, moto_OR=mo[0], moto_alt=mo[1], moto_ust=mo[2],
                            oto_OR=ot[0], oto_alt=ot[1], oto_ust=ot[2]))
        if not dus:
            for ad, w in [("1617_belgesiz", {"yas[16-17]": 1, "moto×yas[16-17]": 1, "belge[Yok]": 1}),
                          ("1617_belgeli", {"yas[16-17]": 1, "moto×yas[16-17]": 1})]:
                x = q.kontrast(r, w)
                S.update({f"hj_q_{ad}": x[0], f"hj_q_{ad}_alt": x[1], f"hj_q_{ad}_ust": x[2]})
    t = pd.DataFrame(out)
    write_table(t.round(4), "hj_kusur_toplam")
    tt = t[t.model.str.startswith("toplam")].set_index("yas")
    for g, k in [("<16", "lt16"), ("16-17", "16_17"), ("18-24", "18_24")]:
        for a in ("moto_OR", "moto_alt", "moto_ust", "oto_OR", "oto_alt", "oto_ust"):
            S[f"hj_qt_{k}_{a}"] = tt.loc[g, a]
    return t


def tasiyan(c):
    """Age of the rider by age of the injured or killed child passenger, 2020-2025."""
    y = c[(c.mod_kaza == "Motosiklet") & (c.rg == "yolcu")][["yil", "kaza_id", "arac_id", "yas"]]
    a = read_layer("arac_feat", columns=["yil", "kaza_id", "arac_id", "surucu_yas"])
    y = y.merge(a, on=["yil", "kaza_id", "arac_id"], how="left")
    y["surucu"] = pd.cut(y.surucu_yas, [-1, 17, 24, 64, 120], labels=["<18", "18-24", "25-64", "65+"]).astype(str)
    y.loc[y.surucu_yas.isna(), "surucu"] = "bilinmiyor"
    y["yolcu_yas"] = pd.cut(y.yas, [-1, 6, 11, 17], labels=["0-6", "7-11", "12-17"]).astype(str)
    w = y.yil >= 2020
    t = pd.crosstab(y[w].yolcu_yas, y[w].surucu, normalize="index") * 100
    write_table(t.reset_index().round(1), "hj_tasiyan")
    tum = y[w].surucu.value_counts(normalize=True) * 100
    for g in ["<18", "18-24", "25-64"]:
        S[f"hj_tasiyan_{g.replace('<', 'lt').replace('-', '_')}"] = tum.get(g, 0)
    S["hj_tasiyan_06_25_64"] = t.loc["0-6", "25-64"]
    S["hj_tasiyan_1217_lt18"] = t.loc["12-17", "<18"]
    return t


def main():
    with log_block("14_fault_age_carriers") as lg:
        c = cocuk()
        olgu_olum(c)
        gecis_1517()
        lg.add(kusur_toplam().round(2).to_string(index=False))
        lg.add(tasiyan(c).round(1).to_string())
        out = pd.DataFrame({"anahtar": list(S), "deger": [float(v) for v in S.values()]})
        write_table(out, "hj_sayilar")


if __name__ == "__main__":
    main()
