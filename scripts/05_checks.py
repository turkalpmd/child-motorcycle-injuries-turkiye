"""Check record counts, linkage, and the external denominators before the analyses."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.config import EXTERNAL
from motorx.io import check_counts, log_block, read_layer, write_table


def main():
    with log_block("05_checks") as lg:
        ka = read_layer("kaza_feat", columns=["yil", "kaza_id"])
        ar = read_layer("arac_feat", columns=["yil", "kaza_id"])
        ki = read_layer("kisi_feat", columns=["yil", "kaza_id"])
        c = read_layer("cift", columns=["yil", "kaza_id", "uygun_F1"])
        n = dict(n_kaza=len(ka), n_arac=len(ar), n_kisi=len(ki),
                 n_cift=c[c.uygun_F1].groupby(["yil", "kaza_id"]).ngroups)
        check_counts(**n)
        assert not ka.duplicated().any(), "duplicate crash identifiers"
        for ad, d in [("vehicle", ar), ("person", ki)]:
            m = d.merge(ka, on=["yil", "kaza_id"], how="left", indicator=True)._merge
            lg.add(f"{ad} records linked to a crash: {100 * m.eq('both').mean():.3f}%")
        for f in ("motosiklet_parki_il.csv", "nufus_il_cocuk.csv", "nufus_il_yas.csv"):
            d = pd.read_csv(EXTERNAL / f)
            assert d[d.yil.between(2013, 2025)].groupby("yil").il_kodu.nunique().eq(81).all(), f
        write_table(pd.DataFrame({"anahtar": list(n), "deger": list(n.values())}), "n_sayilar")


if __name__ == "__main__":
    main()
