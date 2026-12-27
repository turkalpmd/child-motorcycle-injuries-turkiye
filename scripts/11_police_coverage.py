"""Coverage of the police records: police-area counts divided by national counts (police and gendarmerie, TurkStat).

TurkStat road traffic accident tables (JSON-stat): crashes and deaths by province, vehicles in casualty crashes by type, and
deaths of motorcycle riders."""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.config import EXTERNAL
from motorx.io import jsonstat_long, read_layer, write_table

RAW = EXTERNAL / "raw_tuik"


def tuik(ad):
    """Read one TurkStat table."""
    d = jsonstat_long(json.load(open(RAW / f"{ad}.jsonstat.json")))
    d["value"] = pd.to_numeric(d.value, errors="coerce")
    d["yil"] = d.TIME_PERIOD.astype(int)
    return d


def main():
    # national counts
    a = tuik("DF_TRAFIK_KAZA_OLU_YARALI_V2")
    a = a[(a.REF_AREA == "TR") & (a.KAZA_OLUM_DURUM.isin(["_T", "_Z"]))]
    ulus = a.pivot_table(index="yil", columns="TRAFIK_KAZA_GOSTERGE", values="value", aggfunc="sum")
    ulus = ulus.rename(columns={"9": "tuik_kaza", "10": "tuik_olu"})[["tuik_kaza", "tuik_olu"]]
    v = tuik("DF_TRAFIK_KAZA_OLUMLU_YARALANMALI_KAZA_SURUCU_V2")
    v = v[(v.TRAFIK_KAZA_GOSTERGE == "21") & v.KAZA_OLUM_DURUM.isin(["_T", "_Z"])]
    v = v.pivot_table(index="yil", columns="TASIT_CINSI", values="value", aggfunc="sum")
    ulus["tuik_arac_moto"] = v["7"]
    ulus["tuik_arac_oto"] = v["1"]
    ulus["tuik_arac_tum"] = v["_T"]
    iy = tuik("DF_TRAFIK_KAZA_INCINEBILIR_YOL_KULLANICI_PAY_V1")
    iy = iy[(iy.INCINEBILIR_YOL_KULLANICI_TURU == "2") & (iy.TRAFIK_KAZA_GOSTERGE == "16") & (iy.UNIT_MEASURE == "PN")]
    ulus["tuik_moto_olu"] = iy.groupby("yil").value.sum()
    so = tuik("DF_TRAFIK_KAZA_OLUMLU_YARALANMALI_KAZA_SURUCU_V2")
    so = so[(so.TRAFIK_KAZA_GOSTERGE == "14") & (so.KAZA_OLUM_DURUM == "_T") & (so.TASIT_CINSI == "7")]
    ulus["tuik_moto_olu"] = ulus.tuik_moto_olu.fillna(so.groupby("yil").value.sum())   # 2015-2017: deaths of riders

    # police areas (this study)
    kz = read_layer("kaza_feat", columns=["yil", "moto_var"])
    ar = read_layer("arac", columns=["yil", "AracCinsi"])
    ks = read_layer("kisi_feat", columns=["yil", "olu", "rol", "arac_grubu"])
    egm = pd.DataFrame({
        "egm_kaza": kz.groupby("yil").size(),
        "egm_olu": ks[ks.olu == 1].groupby("yil").size(),
        "egm_arac_moto": ar[ar.AracCinsi.isin(["4-Motosiklet", "3-Motorlu Bisiklet"])].groupby("yil").size(),
        "egm_arac_oto": ar[ar.AracCinsi == "5-Otomobil"].groupby("yil").size(),
        "egm_arac_tum": ar.groupby("yil").size(),
        # TurkStat counts deaths of riders only; the same definition is used here
        "egm_moto_olu": ks[(ks.olu == 1) & (ks.rol == "Sürücü") & (ks.arac_grubu == "Motosiklet/moped")].groupby("yil").size(),
    })
    t = ulus.join(egm, how="inner")
    for k in ["kaza", "olu", "arac_moto", "arac_oto", "arac_tum", "moto_olu"]:
        t[f"kapsam_{k}"] = t[f"egm_{k}"] / t[f"tuik_{k}"]
    t["kapsam_arac_moto_dis"] = (t.egm_arac_tum - t.egm_arac_moto) / (t.tuik_arac_tum - t.tuik_arac_moto)
    t["moto_goreli_kapsam"] = t.kapsam_arac_moto / t.kapsam_arac_moto_dis
    t = t.reset_index(names="yil")
    write_table(t.round(4), "kapsam_tuik")
    k = t.set_index("yil").loc[2018:2023]
    S = dict(tuik_kapsam_arac_min=100 * k.kapsam_arac_moto.min(), tuik_kapsam_arac_max=100 * k.kapsam_arac_moto.max(),
             tuik_kapsam_olu_min=100 * k.kapsam_moto_olu.min(), tuik_kapsam_olu_max=100 * k.kapsam_moto_olu.max())
    write_table(pd.DataFrame({"anahtar": list(S), "deger": list(S.values())}), "kapsam_sayilar")


if __name__ == "__main__":
    main()
