"""Collect the numbers cited in the article text into one table (output/tables/t_text_numbers.csv: key, value)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.config import PROC, TABLES
from motorx.io import write_table


def T(ad):
    return pd.read_csv(TABLES / f"t_{ad}.csv")


def main():
    v = {}
    for f in sorted(TABLES.glob("t_*_sayilar.csv")):
        e = pd.read_csv(f)
        assert not set(e.anahtar) & set(v), f"duplicate key in {f.name}"
        v.update(dict(zip(e.anahtar, e.deger)))

    # crashes by series and period
    u = pd.read_parquet(PROC / "panel_il_ay.parquet").groupby("yil").sum(numeric_only=True)
    v["eskuter_kaza"] = u.kaza_E.sum()
    for ad, c in [("moto", "kaza_M"), ("diger", "kaza_N")]:
        v[f"t1_{ad}_2013_19_kaza"] = u.loc[2013:2019, c].sum()
        v[f"t1_{ad}_2020_25_kaza"] = u.loc[2020:2025, c].sum()

    # observed vs expected
    P = T("gozlenen_beklenen").set_index("sonuc")
    for h in ("P3a", "P3b"):
        for c in ("rrr", "rrr_alt", "rrr_ust", "fazla", "fazla_alt", "fazla_ust"):
            v[f"{h}_{c}"] = P.loc[h, c]
    v["oy_cocuk_fark_max"] = max(abs(v["oy_P3a_fark_pct"]), abs(v["oy_P3b_fark_pct"]))

    # rate ratios by age group (Figure 1 legend); riders with unknown license status (Figure 2 legend)
    for g, z in T("jp_oran").groupby("yas_grubu"):
        z = z.set_index("yil")
        rate = lambda a, b: z.moto.loc[a:b].sum() / z.nufus.loc[a:b].sum()
        v[f"jp_yas_kat_{g.replace('-', '_').replace('<', 'lt')}"] = rate(2023, 2025) / rate(2015, 2019)
    z = T("jk_ehliyet_donem").query("rg == 's1617' and ehliyet == 'bilinmiyor'")
    v["jk_eh_s1617_bilinmiyor_kz"], v["jk_eh_s1617_bilinmiyor_olu"] = z.kazazede.sum(), z.olu.sum()
    # passengers who died: age of the rider not recorded
    v["jk_op_yolcu_tasiyan_eksik_pct"] = 100 - sum(v[f"jk_op_yolcu_tasiyan_{g}_pct"] for g in ("lt18", "18_24", "25_64", "65p"))

    # 2016 licensing-age change
    r = T("reform_ddd").iloc[0]
    v.update(r1_irr=r.irr, r1_alt=r.alt95, r1_ust=r.ust95)
    ri = T("reform_ri")
    v["ri_n"] = len(ri)
    v["ri_p"] = (1 + (ri.b.abs() >= abs(np.log(r.irr)) - 1e-12).sum()) / (len(ri) + 1)

    # fault and negative control
    q = T("aile_Q").set_index("hipotez").loc["Q2"]
    v.update(Q2_or=q.OR, Q2_alt=q.alt95, Q2_ust=q.ust95)
    m = T("negatif_kontrol")
    for ad, i in [("m2_olum", 0), ("m2_nk", 2)]:
        v.update({f"{ad}_or": m.OR[i], f"{ad}_alt": m.alt95[i], f"{ad}_ust": m.ust95[i]})
    write_table(pd.DataFrame({"anahtar": list(v), "deger": [float(x) for x in v.values()]}), "text_numbers")


if __name__ == "__main__":
    main()
