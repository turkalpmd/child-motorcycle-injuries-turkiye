"""New registrations (share and type of motorcycles) and income per person by province."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.config import EXTERNAL, IL_ADI
from motorx.io import jsonstat_long, write_table

TRMAP = str.maketrans("çğıöşüÇĞİÖŞÜâÂîÎ", "cgiosuCGIOSUaAiI")


def eurostat(kod, sutun):
    """One Eurostat table for Turkiye, years in rows."""
    d = pd.read_csv(EXTERNAL / f"eurostat_{kod}.csv")
    return d[d.geo == "TR"].pivot_table(index="time", columns=sutun, values="value")


def tescil():
    """Motorcycle share of new motorcycle and car registrations (TurkStat) and motorcycle type (Eurostat)."""
    t = pd.read_csv(EXTERNAL / "motosiklet_parki_aylik.csv")
    y = t[t.arac_turu.isin(["otomobil", "motosiklet"])].pivot_table(index="yil", columns="arac_turu", values="yeni_kayit",
                                                                    aggfunc="sum")
    y["moto_pay"] = 100 * y.motosiklet / (y.motosiklet + y.otomobil)
    y["moped"] = eurostat("road_eqr_mopeds", ["vehicle", "mot_nrg"])[("MOP", "TOTAL")]
    mo = eurostat("road_eqr_motors", "engine")
    y["moto_le125"], y["moto_gt125"] = mo.CC_LE125, mo.CC_GT125
    y = y.loc[2013:2025]
    # mopeds + motorcycles (Eurostat) = motorcycles (TurkStat)
    assert (y.moped + y.moto_le125 + y.moto_gt125 - y.motosiklet).abs().max() <= 0.005 * y.motosiklet.max()
    write_table(y.reset_index(), "tescil_yillik")
    S = {f"tescil_pay_{k}": y.loc[k, "moto_pay"] for k in (2016, 2019, 2024)}
    art = (y.loc[2024] - y.loc[2016])[["moped", "moto_le125", "moto_gt125"]]
    S["artis_moped_pay"], S["artis_le125_pay"] = 100 * art.moped / art.sum(), 100 * art.moto_le125 / art.sum()
    write_table(pd.DataFrame({"anahtar": list(S), "deger": list(S.values())}), "tescil_sayilar")


def il_gelir():
    """Income per person by province relative to the national value, mean of 2018-2019 (log)."""
    j = json.load(open(EXTERNAL / "raw_tuik" / "DF_UH_BH_KISI_BASI.jsonstat.json"))
    lab = j["dimension"]["REF_AREA"]["category"]["label"]
    d = jsonstat_long(j)
    d = d[(d.UNIT_MEASURE == "TRY") & d.DUZEY_SEVIYE.isin(["0", "3"]) & d.TIME_PERIOD.isin(["2018", "2019"])].copy()
    d["value"] = d.value.astype(float)
    kod = {v: k for k, v in IL_ADI.items()}
    d["il_kodu"] = d.REF_AREA.map(lambda c: 0 if c == "TR" else kod.get(lab[c].translate(TRMAP).upper().replace(" ", "")))
    assert d.il_kodu.notna().all() and d.il_kodu.nunique() == 82, "province names"
    g = d.groupby("il_kodu").value.mean()
    write_table(np.log(g.drop(0) / g[0]).rename("log_gelir").reset_index().astype({"il_kodu": int}), "il_gelir")


if __name__ == "__main__":
    tescil()
    il_gelir()
