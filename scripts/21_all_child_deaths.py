"""Child casualties and deaths in all crashes compared with the baseline trend, per child population.

Quasi-Poisson model of yearly counts with population offset, fitted to 2013-2019 (casualties) or 2015-2019 (deaths); intervals from
draws of a t distribution with the residual df."""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.config import EXTERNAL, PROC, SEED
from motorx.excess import B_YIL, cok_cek, pearson_olcek
from motorx.io import log_block, write_table

S = {}


def main():
    with log_block("21_all_child_deaths") as lg:
        p = pd.read_parquet(PROC / "panel_il_ay.parquet").groupby("yil")[
            ["cocuk_kazazede_M", "cocuk_kazazede_N", "cocuk_olu_M", "cocuk_olu_N"]].sum()
        y = pd.DataFrame({"cocuk": p.cocuk_kazazede_M + p.cocuk_kazazede_N, "cocuk_olu": p.cocuk_olu_M + p.cocuk_olu_N})
        y["nufus"] = pd.read_csv(EXTERNAL / "nufus_il_cocuk.csv").groupby("yil").nufus.sum()
        y = y.reset_index()
        y["t"] = y.yil - 2013
        sat = []
        for kod, seri, bas in [("cocuk", "tüm çocuk kazazede / çocuk nüfusu", 2013), ("cocuk_olu", "tüm çocuk ölümü / çocuk nüfusu", 2015)]:
            d = y[y.yil >= bas].reset_index(drop=True)
            tb = d.yil <= 2019
            X = sm.add_constant(d[["t"]])
            g = sm.GLM(d.loc[tb, kod], X[tb], family=sm.families.Poisson(), offset=np.log(d.loc[tb, "nufus"]))
            m = g.fit(scale=pearson_olcek(g))
            cek = cok_cek(m.params, m.cov_params(), B_YIL, np.random.default_rng(SEED), sd=m.df_resid)
            cf = np.exp(X.to_numpy() @ m.params.to_numpy()) * d.nufus.to_numpy()
            cfb = np.exp(X.to_numpy() @ cek.T) * d.nufus.to_numpy()[:, None]
            for donem, a, b in [("2020-25", 2020, 2025), ("2020-22", 2020, 2022), ("2023-25", 2023, 2025)]:
                w = d.yil.between(a, b).to_numpy()
                o, c, cb = d[kod].to_numpy(float)[w].sum(), cf[w].sum(), cfb[w].sum(0)
                r = dict(seri=seri, donem=donem, gozlenen=o, beklenen=c, fazla=o - c, fazla_alt=np.percentile(o - cb, 2.5),
                         fazla_ust=np.percentile(o - cb, 97.5), oran=o / c, oran_alt=np.percentile(o / cb, 2.5),
                         oran_ust=np.percentile(o / cb, 97.5))
                sat.append(r)
                for k in ("oran", "oran_alt", "oran_ust"):
                    S[f"hl_net_{kod}_{donem.replace('-', '_')}_{k}"] = r[k]
        t = pd.DataFrame(sat)
        write_table(t.round(3), "hl_net_donem")
        write_table(pd.DataFrame({"anahtar": list(S), "deger": list(S.values())}), "hl_sayilar")
        lg.add(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
