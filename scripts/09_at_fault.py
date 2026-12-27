"""Odds of being at fault in 2-vehicle crashes: license- and alcohol-adjusted contrasts under 6 fault definitions.

Q1 motorcycle vs car (reference age); Q2 riders aged 16-17 vs 35-54 years; Q3 unlicensed vs licensed; Q4 alcohol vs none.
Holm adjustment and E-values for the main definition (F1)."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.fault import evalue, fit_bt, holm, kontrast
from motorx.io import log_block, read_layer, write_table


def main():
    with log_block("09_at_fault") as lg:
        c = read_layer("cift")
        Q = {"Q1 motosiklet vs otomobil (35-54 yaş, belgeli, alkolsüz, gündüz)": {"mod[Motosiklet/moped]": 1},
             "Q2 motosikletli 16-17 vs 35-54": {"yas[16-17]": 1, "moto×yas[16-17]": 1},
             "Q3 belgesiz vs belgeli": {"belge[Yok]": 1},
             "Q4 alkollü vs alkolsüz": {"alkol[Alkollü]": 1}}
        rows = []
        for f in ["F1", "F2", "F3", "F4", "F5", "F6"]:
            r, n = fit_bt(c, f"uygun_{f}", f"kusurlu_{f}")
            for ad, w in Q.items():
                o, lo, hi, pv = kontrast(r, w)
                rows.append(dict(tanim=f, hipotez=ad[:2], kontrast=ad, n_kaza=n, OR=o, alt95=lo, ust95=hi, p=pv))
            lg.add(f"{f}: n={n:,} | " + " | ".join(f"{x['hipotez']} {x['OR']:.2f}" for x in rows[-4:]))
        t = pd.DataFrame(rows)
        f1 = t[t.tanim == "F1"].copy()
        f1["p_holm"] = holm(f1.p)
        ev = f1.apply(lambda x: evalue(x.OR, x.alt95, x.ust95), axis=1)
        f1["E_deger"] = [e[0] for e in ev]; f1["E_deger_GA"] = [e[1] for e in ev]
        write_table(f1.round(4), "aile_Q")
        write_table(t.round(4), "qie_tanim_duyarlilik")
        lg.add(f1[["kontrast", "OR", "alt95", "ust95", "p_holm", "E_deger"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
