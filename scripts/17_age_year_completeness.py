"""Child casualties and deaths by single year of age, year, and role; missing age and sex; completeness of driver fields."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.io import log_block, read_layer, write_table

BOS = {"Belirtilmemiş", "Belirtilmemis", "Bilinmiyor", "Tespit Edilemedi", "Kontrol Edilemedi"}


def main():
    with log_block("17_age_year_completeness") as lg:
        e = read_layer("kisi_feat", columns=["yil", "rol", "yas", "sonuc", "arac_grubu", "cinsiyet", "mod_kaza"])
        e = e[e.sonuc.isin(["Ölü", "Yaralı"])]
        k = e[e.mod_kaza.eq("Motosiklet") & e.yas.notna() & (e.yas < 18)].copy()
        k["yas"] = k.yas.astype(int)
        surucu = k.rol.eq("Sürücü") & k.arac_grubu.eq("Motosiklet/moped")
        k["rg"] = np.select([surucu & (k.yas < 16), surucu, k.rol.eq("Yolcu"), k.rol.eq("Yaya")],
                            ["s16alti", "s1617", "yolcu", "yaya"], "diger")
        k["olu"] = k.sonuc.eq("Ölü")
        t = k.groupby(["yil", "yas", "rg"]).agg(n=("olu", "size"), olu=("olu", "sum")).reset_index()
        write_table(t, "jf_cocuk_yas_yil")
        lg.add(t.groupby("yil")[["n", "olu"]].sum().to_string())

        # missing age and sex among all casualties
        S = dict(jf_kazazede_n=len(e), jf_yas_eksik_n=e.yas.isna().sum(), jf_yas_eksik_pct=100 * e.yas.isna().mean(),
                 jf_cins_eksik_n=(~e.cinsiyet.isin(["Erkek", "Kadin"])).sum())
        write_table(pd.DataFrame({"anahtar": list(S), "deger": [float(v) for v in S.values()]}), "jf_sayilar")

        # driver age and fault code recorded, % of vehicles
        a = read_layer("arac_feat", columns=["yil", "surucu_yas", "kusur1"])
        ad = a.groupby("yil")[["surucu_yas", "kusur1"]].agg(lambda s: 100 * (s.notna() & ~s.isin(BOS)).mean())
        write_table(ad.round(1).reset_index(), "kesif_alan_doluluk")


if __name__ == "__main__":
    main()
