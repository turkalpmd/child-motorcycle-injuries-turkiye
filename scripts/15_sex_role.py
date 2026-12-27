"""Child casualties and deaths by sex and role, yearly means for 2015-2019 and 2020-2025."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.io import log_block, read_layer, write_table


def cocuklar():
    """Child casualties with role and period."""
    k = read_layer("kisi_feat", columns=["yil", "il_kodu", "rol", "yas", "sonuc", "arac_grubu", "mod_kaza", "cinsiyet"])
    c = k[k.sonuc.isin(["Ölü", "Yaralı"]) & (k.yas < 18) & k.mod_kaza.isin(["Motosiklet", "Diğer"])].copy()
    moto = c.arac_grubu.eq("Motosiklet/moped")
    c["rg"] = np.select([(c.rol == "Sürücü") & moto & (c.yas < 16), (c.rol == "Sürücü") & moto,
                         (c.rol == "Yolcu") & moto, c.rol.eq("Yaya")], ["s16alti", "s1617", "yolcu", "yaya"], "diger")
    c["olu"] = c.sonuc.eq("Ölü")
    c["donem"] = np.select([c.yil.between(2015, 2019), c.yil >= 2020], ["2015-19", "2020-25"], "2013-14")
    return c


def cinsiyet_rol(c):
    """Yearly means by sex and role."""
    m = c[(c.mod_kaza == "Motosiklet") & (c.donem != "2013-14") & c.cinsiyet.isin(["Erkek", "Kadin"])]
    yil = {"2015-19": 5, "2020-25": 6}
    t = (m.groupby(["cinsiyet", "rg", "donem"]).agg(kz=("olu", "size"), olu=("olu", "sum")).reset_index())
    t["kz_yillik"] = t.kz / t.donem.map(yil); t["olu_yillik"] = t.olu / t.donem.map(yil)
    w = t.pivot_table(index=["cinsiyet", "rg"], columns="donem", values=["kz_yillik", "olu_yillik"]).reset_index()
    w.columns = ["_".join(x).strip("_") for x in w.columns]
    w["kz_kat"] = w["kz_yillik_2020-25"] / w["kz_yillik_2015-19"]
    write_table(w.round(3), "jn_cinsiyet_rol")
    return w


def main():
    with log_block("15_sex_role") as lg:
        c = cocuklar()
        lg.add(cinsiyet_rol(c).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
