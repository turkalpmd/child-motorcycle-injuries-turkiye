"""Negative control for license status.

Motorcycle-car crashes in which the car driver alone was at fault: the rider's license status cannot have caused the crash
and should not be associated with injury among the car occupants. Logistic models adjusted for year, urban area, speed limit,
darkness, crash type, age, and sex, with SEs clustered by crash."""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.io import log_block, read_layer, write_table

ADJ = "C(yil) + kentsel_i + C(hiz_bant) + karanlik_i + C(olus) + C(yas_g) + erkek"


def logit_or(d, y, x, adj=ADJ, cl="kaza_uid"):
    """OR for x from a logistic model with SEs clustered by crash."""
    mod = smf.glm(f"{y} ~ {x} + {adj}", d, family=sm.families.Binomial())
    g = d.loc[mod.data.row_labels, cl].astype("category").cat.codes.to_numpy()
    r = mod.fit(cov_type="cluster", cov_kwds={"groups": g})
    b, se = r.params[x], r.bse[x]
    return dict(OR=np.exp(b), alt95=np.exp(b - 1.96 * se), ust95=np.exp(b + 1.96 * se),
                p=2 * stats.norm.sf(abs(b / se)), b=b, se=se, n=int(r.nobs), olay=int(d[y].sum()))


def main():
    with log_block("10_negative_control") as lg:
        a = read_layer("arac_feat", columns=[
            "yil", "kaza_id", "arac_id", "kaza_uid", "arac_grubu", "olu",
            "belge", "surucu_yas", "surucu_cinsiyet", "kentsel", "hiz_bant", "karanlik", "olus_turu",
            "n_arac", "surucu_var"])
        k = read_layer("kisi_feat", columns=["yil", "kaza_id", "arac_id", "rol", "sonuc"])
        kz = k[(k.rol != "Yaya") & k.sonuc.isin(["Ölü", "Yaralı"])].groupby(["yil", "kaza_id", "arac_id"]).size()
        a = a.join(kz.rename("arac_kazazede"), on=["yil", "kaza_id", "arac_id"])
        a["arac_kazazede"] = a.arac_kazazede.fillna(0)
        # casualties in the other vehicle (2-vehicle crashes)
        iki = a[a.n_arac == 2].sort_values(["yil", "kaza_id", "arac_id"])
        ters = iki.groupby(["yil", "kaza_id"]).arac_kazazede.transform(lambda s: s.iloc[::-1].values)
        a.loc[iki.index, "karsi_kazazede"] = ters.values

        m = a[a.arac_grubu.eq("Motosiklet/moped") & a.surucu_var & (a.yil >= 2015)].copy()
        m["yil"] = m.yil.astype(int)
        m["kentsel_i"] = m.kentsel.fillna(False).astype(int)
        m["karanlik_i"] = m.karanlik.fillna(False).astype(int)
        m["erkek"] = m.surucu_cinsiyet.eq("Erkek").astype(int)
        m["olus"] = m.olus_turu.fillna("bilinmiyor")
        m["yas_g"] = pd.cut(m.surucu_yas, [-1, 17, 24, 34, 54, 120], labels=["<18", "18-24", "25-34", "35-54", "55+"]
                            ).astype(str)
        m["hiz_bant"] = m.hiz_bant.fillna("50")
        m["olum"] = (m.olu == 1).astype(int)
        m["karsi_yaralanma"] = (m.karsi_kazazede > 0).astype(int)

        c = read_layer("cift", columns=["yil", "kaza_id", "arac_id", "arac_grubu", "karsi_arac_grubu",
                                        "kusurlu_F1", "karsi_kusurlu_F1", "uygun_F1"])
        mc = c[c.uygun_F1 & c.arac_grubu.eq("Motosiklet/moped") & c.karsi_arac_grubu.eq("Otomobil")
               & ~c.kusurlu_F1 & c.karsi_kusurlu_F1][["yil", "kaza_id", "arac_id"]]
        d2 = m.merge(mc, on=["yil", "kaza_id", "arac_id"])
        d2 = d2[d2.belge.isin(["Var", "Yok"])].copy()
        d2["belgesiz"] = d2.belge.eq("Yok").astype(int)
        d2["surucu_kazazede"] = (d2.arac_kazazede > 0).astype(int)
        lg.add(f"riders with known license status, car driver alone at fault: {len(d2):,}")
        rows = []
        for s, ad in [("olum", "death of the rider"), ("surucu_kazazede", "injury of a motorcycle occupant"),
                      ("karsi_yaralanma", "negative control: injury of a car occupant")]:
            rows.append(dict(sonuc=ad, **logit_or(d2, s, "belgesiz")))
        t = pd.DataFrame(rows)
        write_table(t.drop(columns=["b", "se"]), "negatif_kontrol")
        lg.add(t[["sonuc", "OR", "alt95", "ust95", "p", "n", "olay"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
