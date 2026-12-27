"""The 2016 change in the motorcycle licensing age, by license status of 16-year-old riders.

Triple difference and event study for all riders and for unlicensed riders only (unknown status counted as licensed), and yearly
counts of riders aged 14-16 years by license status."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx import reform as R
from motorx.io import log_block, read_layer, write_table


def main():
    with log_block("18_reform_by_license") as lg:
        k = read_layer("kisi_feat", columns=["yas", "rol", "arac_grubu", "sonuc", "ay_donem", "belgesiz", "yil"])
        k = k[k.yas.isin([14, 15, 16]) & k.sonuc.isin(["Ölü", "Yaralı"])].copy()
        surucu = (k.rol == "Sürücü") & k.arac_grubu.eq("Motosiklet/moped")
        k["mod"] = np.select([surucu, k.rol.eq("Yaya"), (k.rol == "Sürücü") & k.arac_grubu.eq("Bisiklet"),
                              k.rol.eq("Yolcu")], R.MODLAR, default="diger")
        k = k[k["mod"] != "diger"]
        k["yas"] = k.yas.astype(int)
        S, rows = {}, []
        for ad, alt in [("tüm sürücüler", k), ("yalnız ehliyetsiz sürücüler", k[~(surucu.loc[k.index] & ~k.belgesiz)])]:
            p = R.panel(alt, "2013-01", "2019-12")
            p["d"] = ((p.yas == 16) & (p["mod"] == "moto_surucu") & (p.ay_donem >= "2016-01")).astype(int)
            rows.append(R.b_satir(ad, R.fit(p, "d"), "d"))
            p["yil"] = p.ay_donem.str[:4].astype(int)
            yy = [2013, 2014, 2016, 2017, 2018, 2019]
            for y in yy:
                p[f"e{y}"] = ((p.yas == 16) & (p["mod"] == "moto_surucu") & (p.yil == y)).astype(int)
            re_ = R.fit(p, " + ".join(f"e{y}" for y in yy))
            for y in yy:
                rows.append(R.b_satir(f"{ad}: olay {y}", re_, f"e{y}"))
        t = pd.DataFrame(rows)
        write_table(t.round(4), "rb_ddd")
        lg.add(t[["analiz", "irr", "alt95", "ust95"]].round(3).to_string(index=False))
        r1, rb = t.iloc[0], t[t.analiz == "yalnız ehliyetsiz sürücüler"].iloc[0]
        S.update(rb_tum_irr=r1.irr, rb_tum_alt=r1.alt95, rb_tum_ust=r1.ust95,
                 rb_belgesiz_irr=rb.irr, rb_belgesiz_alt=rb.alt95, rb_belgesiz_ust=rb.ust95)

        # yearly counts, 2013-2025
        s = k[k["mod"] == "moto_surucu"].assign(belge=lambda z: np.where(z.belgesiz, "ehliyetsiz", "ehliyetli"))
        y = s.groupby(["yil", "yas", "belge"]).size().unstack(["yas", "belge"], fill_value=0)
        y.columns = [f"y{a}_{b}" for a, b in y.columns]
        y = y.reset_index()
        write_table(y, "rb_yillik")
        lg.add(y.to_string(index=False))

        # observed vs expected number of 16-year-old riders in 2016-2019, given the change among 15-year-olds
        on, son = y[y.yil.between(2013, 2015)].mean(), y[y.yil.between(2016, 2019)].mean()
        kat15 = son["y15_ehliyetsiz"] / on["y15_ehliyetsiz"]
        for b in ("ehliyetsiz", "ehliyetli"):
            S[f"rb_16_{b}_1315"], S[f"rb_16_{b}_1619"] = on[f"y16_{b}"], son[f"y16_{b}"]
            S[f"rb_16_{b}_fazla"] = son[f"y16_{b}"] - on[f"y16_{b}"] * kat15
        S.update(rb_15_1315=on["y15_ehliyetsiz"], rb_15_1619=son["y15_ehliyetsiz"], rb_15_kat=kat15,
                 rb_16_ehliyetsiz_kat=son["y16_ehliyetsiz"] / on["y16_ehliyetsiz"])
        top = S["rb_16_ehliyetsiz_fazla"] + S["rb_16_ehliyetli_fazla"]
        S["rb_ehliyetsiz_pay_pct"] = 100 * S["rb_16_ehliyetsiz_fazla"] / top
        for ya in (14, 15):
            S[f"rb_{ya}_kat_2025"] = y.loc[y.yil == 2025, f"y{ya}_ehliyetsiz"].iloc[0] / on[f"y{ya}_ehliyetsiz"]
        for yil_ in (2023, 2024, 2025):
            r_ = y[y.yil == yil_].iloc[0]
            S[f"rb_15_{yil_}"], S[f"rb_16_ehliyetsiz_{yil_}"] = r_["y15_ehliyetsiz"], r_["y16_ehliyetsiz"]
        write_table(pd.DataFrame({"anahtar": list(S), "deger": [float(v) for v in S.values()]}), "rb_sayilar")
        lg.add(", ".join(f"{a}={v:.4g}" for a, v in S.items()))


if __name__ == "__main__":
    main()
