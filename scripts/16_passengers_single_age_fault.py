"""Vehicle assignment of passengers in 2022-2023, yearly deaths by period, single year of age, and fault definitions F1-F6."""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.config import PROC
from motorx.fault import kontrast, ozellik
from motorx.io import log_block, read_layer, write_table

S = {}


def kisiler():
    """Casualties of all ages in motorcycle-involved crashes, with their role."""
    k = read_layer("kisi_feat", columns=["yil", "rol", "yas", "sonuc", "arac_grubu", "mod_kaza"])
    k = k[k.sonuc.isin(["Ölü", "Yaralı"]) & k.mod_kaza.eq("Motosiklet") & k.yas.notna()].copy()
    moto = k.arac_grubu.eq("Motosiklet/moped")
    k["rg"] = np.select([(k.rol == "Sürücü") & moto, (k.rol == "Yolcu") & moto], ["surucu", "moto_yolcu"], "diger")
    return k


def yolcu_atama(k):
    """Largest share of the 2023 motorcycle passengers that a change in vehicle assignment could explain: decrease in
    passengers assigned to cars and other vehicles from 2022 to 2023, relative to motorcycle passengers in 2023."""
    y = k[k.rol.eq("Yolcu")].groupby(["yil", "arac_grubu"]).size().unstack(fill_value=0)
    dusus = (y.loc[2022] - y.loc[2023])[["Otomobil", "Diğer araç"]].sum()
    S["ju_yolcu_kayma_ust_pct"] = 100 * dusus / y.loc[2023, "Motosiklet/moped"]


def donem_olumleri():
    """Mean yearly child deaths in motorcycle-involved crashes by period."""
    y = pd.read_parquet(PROC / "panel_il_ay.parquet").groupby("yil").cocuk_olu_M.sum()
    for ad, sl in [("1519", slice(2015, 2019)), ("2022", slice(2020, 2022)), ("2325", slice(2023, 2025))]:
        S[f"ju_olu_{ad}"] = y.loc[sl].mean()


def tek_yas(k):
    """Riders aged 10-17 years and motorcycle passengers aged 1-11 years by single year of age, yearly means."""
    m = k[k.yil >= 2015]
    out = []
    for rol, yaslar in [("surucu", range(10, 18)), ("moto_yolcu", range(0, 12))]:
        z = m[m.rg.eq(rol) & m.yas.isin(list(yaslar))]
        t = z.groupby([z.yas.astype(int), np.where(z.yil <= 2019, "2015-19", "2020-25")]).size().unstack(fill_value=0)
        t["2015-19"] = t["2015-19"] / 5
        t["2020-25"] = t["2020-25"] / 6
        t["oran"] = t["2020-25"] / t["2015-19"]
        t = t.reset_index()
        t.insert(0, "rol", rol)
        out.append(t)
    write_table(pd.concat(out).round(2), "ju_tek_yas")


def kusur_tanim(lg):
    """Total effect of rider age on being at fault (reference 35-54 years) under 6 fault definitions."""
    c = read_layer("cift")
    out = []
    for f in ["F1", "F2", "F3", "F4", "F5", "F6"]:
        d = c[c[f"uygun_{f}"]].sort_values(["yil", "kaza_id", "arac_id"])
        X = ozellik(d)
        X = X[[x for x in X.columns if not x.startswith(("belge", "alkol"))]]
        A, B = X.iloc[0::2].to_numpy(), X.iloc[1::2].to_numpy()
        y = d[f"kusurlu_{f}"].iloc[0::2].to_numpy().astype(float)
        Z = pd.DataFrame(A - B, columns=X.columns)
        r = sm.Logit(y, Z[Z.columns[(Z != 0).any()]]).fit(disp=0, maxiter=200)
        for g in ("<16", "16-17"):
            o = kontrast(r, {f"yas[{g}]": 1, f"moto×yas[{g}]": 1})
            out.append(dict(tanim=f, yas=g, OR=o[0], alt95=o[1], ust95=o[2], n=len(y)))
    t = pd.DataFrame(out)
    write_table(t.round(4), "ju_kusur_tanim")
    lg.add(t.round(2).to_string(index=False))


def main():
    with log_block("16_passengers_single_age_fault") as lg:
        k = kisiler()
        yolcu_atama(k)
        donem_olumleri()
        tek_yas(k)
        kusur_tanim(lg)
        write_table(pd.DataFrame({"anahtar": list(S), "deger": [float(v) for v in S.values()]}), "ju_sayilar")


if __name__ == "__main__":
    main()
