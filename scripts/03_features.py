"""Add derived variables: crash series, severity, darkness, school term, license status, and vehicle group."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.config import ESKUTER, MOTO_CLASSES, PROC
from motorx.geo import solar_elevation, tz_offset_tr
from motorx.io import check_counts, log_block, read_layer
from motorx.labels import HIZ_BANT, bantla

AGIR_HASAR = {"Agir Hasar", "Hareket Edemez"}          # severe damage, vehicle not drivable
KAZA_KOL = ["hiz_bant", "kentsel", "okul_donemi", "karanlik", "kaza_uid", "hiz_limiti", "saat", "yol_tipi", "yol_sinifi",
            "moto_var", "eskuter_var", "mod_kaza", "ciddiyet", "agir_hasar"]

etiket = lambda s: s.str.replace(r"^\d+-\s*", "", regex=True).str.strip()


def arac_grubu(c):
    """Vehicle group of the person (for pedestrians, of the striking vehicle)."""
    return pd.Series(np.select([c.isin(MOTO_CLASSES), c.eq("Otomobil"), c.eq("Bisiklet"), c.eq(ESKUTER)],
                               ["Motosiklet/moped", "Otomobil", "Bisiklet", "E-skuter"], "Diğer araç"), index=c.index)


def okul_donemi(d):
    """School term: September 15 to June 14."""
    md = d.dt.month * 100 + d.dt.day
    return ~((md >= 615) & (md <= 914))


def main():
    with log_block("03_features") as lg:
        # crashes
        k = read_layer("kaza_analiz")
        ham = read_layer("arac", columns=["yil", "kaza_id", "AracCinsi", "AracHasarDerecesi"])
        ham["esk"] = etiket(ham.AracCinsi).eq(ESKUTER)
        ham["agir"] = etiket(ham.AracHasarDerecesi).isin(AGIR_HASAR)
        k = k.join(ham.groupby(["yil", "kaza_id"]).agg(n_eskuter=("esk", "sum"), agir_hasar=("agir", "any")),
                   on=["yil", "kaza_id"])
        k["moto_var"] = k.n_moto.fillna(0) > 0
        k["eskuter_var"] = k.n_eskuter.fillna(0) > 0
        # crash series: motorcycle-involved, e-scooter only (excluded from both series), other
        k["mod_kaza"] = np.select([k.moto_var, k.eskuter_var], ["Motosiklet", "E-skuter"], "Diğer")
        k["ciddiyet"] = np.select([k.olu > 0, k.agir_hasar.fillna(False)], ["Ölümlü", "Ağır hasar/hareket edemez"], "Hafif")
        k["okul_donemi"] = okul_donemi(k.tarih)
        k["hiz_bant"] = k.hiz_limiti.apply(lambda x: bantla(x, HIZ_BANT) if pd.notna(x) else None)
        k["kentsel"] = k.yerlesim_yeri.eq("Yerl.Yeri")
        # darkness: sun below the horizon at the recorded time and place
        ok = k.koord_ok.fillna(False)
        saat = k.saat.fillna(12) + k.dakika.fillna(0) / 60
        el = pd.Series(np.nan, index=k.index)
        el.loc[ok] = solar_elevation(k.loc[ok, "tarih"].reset_index(drop=True), saat[ok].reset_index(drop=True),
                                     k.loc[ok, "enlem"].reset_index(drop=True), k.loc[ok, "boylam"].reset_index(drop=True),
                                     tz_offset=tz_offset_tr(k.loc[ok, "tarih"]).to_numpy()).to_numpy()
        k["karanlik"] = el < -0.833
        k["kaza_uid"] = k.yil.astype(str) + "_" + k.kaza_id.astype(str)
        k.to_parquet(PROC / "kaza_feat.parquet", index=False)

        # vehicles
        kb = k.set_index(["yil", "kaza_id"])[KAZA_KOL]
        a = read_layer("arac_analiz").join(kb, on=["yil", "kaza_id"])
        a["arac_grubu"] = arac_grubu(a.arac_cinsi)
        a["belgesiz"] = a.belge.eq("Yok")
        a.to_parquet(PROC / "arac_feat.parquet", index=False)

        # persons
        p = read_layer("kisi").join(kb, on=["yil", "kaza_id"])
        p["arac_grubu"] = arac_grubu(p.arac_cinsi.fillna(""))
        av = a.drop_duplicates(["yil", "arac_id"]).set_index(["yil", "arac_id"])[["belgesiz", "kullanim_amaci"]]
        p = p.join(av, on=["yil", "arac_id"])
        p.to_parquet(PROC / "kisi_feat.parquet", index=False)

        check_counts(n_kaza=len(k), n_arac=len(a), n_kisi=len(p))
        lg.add(f"crashes {len(k):,}; vehicles {len(a):,}; persons {len(p):,}")


if __name__ == "__main__":
    main()
