"""Province x month counts for the crash series.

M  crashes involving at least 1 motorcycle or moped
N  crashes without a motorcycle, moped, or e-scooter (control series)
E  crashes with an e-scooter but no motorcycle (excluded from both series)
Child casualties: injured or killed persons aged 1 to 17 years in any role."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.config import IL_ADI, PROC
from motorx.io import check_counts, log_block, read_layer, write_table


def main():
    with log_block("06_panel") as lg:
        ka = read_layer("kaza_feat", columns=["yil", "kaza_id", "ay_donem", "il_kodu", "mod_kaza",
                                              "olu", "ciddiyet"])
        ki = read_layer("kisi_feat", columns=["yil", "kaza_id", "yas", "sonuc", "olu"])
        check_counts(n_kaza=len(ka))
        ka["seri"] = ka.mod_kaza.map({"Motosiklet": "M", "Diğer": "N", "E-skuter": "E"})
        key = ["il_kodu", "ay_donem"]
        k = ka.assign(kaza=1, olumlu_kaza=ka.olu.gt(0).astype(int),
                      agir_hasar_kaza=ka.ciddiyet.eq("Ağır hasar/hareket edemez").astype(int),
                      hafif_kaza=ka.ciddiyet.eq("Hafif").astype(int))
        cols = ["kaza", "olu", "olumlu_kaza", "agir_hasar_kaza", "hafif_kaza"]
        p = k.pivot_table(index=key, columns="seri", values=cols, aggfunc="sum", fill_value=0)
        p.columns = [f"{c}_{s}" for c, s in p.columns]

        # child and adult casualties and child deaths by crash series
        ki = ki.merge(ka[["yil", "kaza_id", "il_kodu", "ay_donem", "seri"]], on=["yil", "kaza_id"])
        kz = ki[ki.sonuc.isin(["Ölü", "Yaralı"]) & ki.yas.notna()].copy()
        kz["cocuk"] = kz.yas < 18
        for s in ["M", "N"]:
            x = kz[kz.seri == s]
            p[f"cocuk_kazazede_{s}"] = x[x.cocuk].groupby(key).size()
            p[f"cocuk_olu_{s}"] = x[x.cocuk].groupby(key).olu.sum()
            p[f"yetiskin_kazazede_{s}"] = x[~x.cocuk].groupby(key).size()
        # complete grid: 81 provinces x 156 months
        aylar = pd.period_range("2013-01", "2025-12", freq="M").astype(str)
        idx = pd.MultiIndex.from_product([range(1, 82), aylar], names=key)
        p = p.reindex(idx).fillna(0).astype(int).reset_index()
        p["yil"] = p.ay_donem.str[:4].astype(int)
        p["ay"] = p.ay_donem.str[5:7].astype(int)
        p["t"] = (p.yil - 2013) * 12 + p.ay - 1
        p["il_adi"] = p.il_kodu.map(IL_ADI)
        assert p[["kaza_M", "kaza_N", "kaza_E"]].to_numpy().sum() == len(ka), "panel total differs from the number of crashes"
        p.to_parquet(PROC / "panel_il_ay.parquet", index=False)
        lg.add(f"panel: {len(p):,} rows (81 provinces x {len(aylar)} months)")

        u = p.drop(columns=["il_kodu", "il_adi"]).groupby(["ay_donem", "yil", "ay", "t"]).sum().reset_index()
        write_table(u, "panel_ulusal_ay")
        yil = u.groupby("yil")[["kaza_M", "kaza_N", "kaza_E", "olu_M", "olu_N", "cocuk_kazazede_M",
                                "cocuk_kazazede_N", "cocuk_olu_M", "cocuk_olu_N"]].sum()
        lg.add(yil.to_string())


if __name__ == "__main__":
    main()
