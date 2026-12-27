"""Driver pairs from 2-vehicle crashes (2 rows per crash) for the at-fault analysis.

Eligible: exactly 2 vehicles, both with a driver. A pair is used under a fault definition when exactly 1 driver was at fault
and no fault code was undetermined.
F1  primary fault code (main analysis)
F2  primary or secondary fault code
F3  objective codes only (right of way, red light, rear-end collision, lane, turning, no entry, no overtaking)
F4  without codes that depend on alcohol or on riding a motorcycle
F5  F1, nonfatal crashes only
F6  F1, 2018 onward (fault labels changed in 2018)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.config import PROC
from motorx.io import check_counts, log_block, read_layer

KUSURSUZ = "Kusursuz"
BILINMIYOR = {"Tespit Edilemedi", "Belirtilmemiş", "Belirtilmemis"}
NESNEL = {
    "Kavşak, geçiş önceliğine uymamak",
    "Kavşak,geçit ve kaplamanın dar old.yerlerde geçiş önc.uymamak",
    "Arkadan çarpmak",
    "Kırmızı ışık veya görevlinin dur işaretine uymamak",
    "Kırmızı ışık veya görevlinin dur işaretinde durmamak",
    "Taşıt giremez trafik işareti bulunan yerlere girmek",
    "Geçme yasağı olan yerlerden geçmek",
    "Şerit izleme ve değiştirme kural.uymamak",
    "Doğrultu değiştirme (dönüş) kurallarına uymamak",
    "Doğrultu Değiştirme (dönüş) kurallarına uymamak",
    "Yaya ve okul geçitlerinde yavaşlamamak, yayalara geçiş hakkı vermemek",
}
DONGUSEL = {
    "Alkollü olarak araç kullanmak",
    "Bisiklet, M.bisiklet ve Motosikletleri kurallara uymadan sürmek",
    "Bisiklet, M.Bisiklet ve motosikletleri kurallara uymadan sürmek",
}


def tam_bir(df, kol):
    """True when exactly 1 driver in the crash was at fault and no fault was undetermined."""
    g = df.groupby(["yil", "kaza_id"])
    n_kus = g[kol].transform("sum")
    n_bil = g["_bilinmiyor"].transform("sum")
    return (n_kus == 1) & (n_bil == 0)


def main():
    with log_block("04_driver_pairs") as lg:
        a = read_layer("arac_feat", columns=[
            "yil", "kaza_id", "arac_id", "arac_cinsi", "arac_grubu", "surucu_yas", "surucu_cinsiyet", "belge", "alkol_durum",
            "kusur1", "kusur2", "surucu_var", "n_arac", "karanlik"])
        ka = read_layer("kaza_feat", columns=["yil", "kaza_id", "olu"]).rename(
            columns={"olu": "kaza_olu"})
        iki = a[a.n_arac == 2].copy()
        lg.add(f"2-vehicle crashes: {iki.groupby(['yil', 'kaza_id']).ngroups:,}")
        iki["_surucu"] = iki.surucu_var.fillna(False)
        both = iki.groupby(["yil", "kaza_id"])["_surucu"].transform("all")
        iki = iki[both].copy()
        lg.add(f"with 2 drivers: {iki.groupby(['yil', 'kaza_id']).ngroups:,}")
        iki = iki.merge(ka, on=["yil", "kaza_id"], how="left")

        k1, k2 = iki.kusur1.fillna(""), iki.kusur2.fillna("")
        iki["_bilinmiyor"] = k1.isin(BILINMIYOR) | k1.eq("")
        f1 = ~k1.isin(BILINMIYOR | {KUSURSUZ, ""})
        f2 = f1 | ~k2.isin(BILINMIYOR | {KUSURSUZ, ""})
        iki["kusurlu_F1"] = f1
        iki["kusurlu_F2"] = f2
        iki["uygun_F1"] = tam_bir(iki, "kusurlu_F1")
        iki["uygun_F2"] = tam_bir(iki, "kusurlu_F2")
        nes = iki.kusurlu_F1 & k1.isin(NESNEL)
        iki["kusurlu_F3"] = iki.kusurlu_F1
        iki["uygun_F3"] = iki.uygun_F1 & nes.groupby([iki.yil, iki.kaza_id]).transform("any")
        dong = iki.kusurlu_F1 & k1.isin(DONGUSEL)
        iki["kusurlu_F4"] = iki.kusurlu_F1
        iki["uygun_F4"] = iki.uygun_F1 & ~dong.groupby([iki.yil, iki.kaza_id]).transform("any")
        iki["kusurlu_F5"] = iki.kusurlu_F1
        iki["uygun_F5"] = iki.uygun_F1 & iki.kaza_olu.eq(0)
        iki["kusurlu_F6"] = iki.kusurlu_F1
        iki["uygun_F6"] = iki.uygun_F1 & iki.yil.ge(2018)

        # the other driver in the same crash
        iki = iki.sort_values(["yil", "kaza_id", "arac_id"]).reset_index(drop=True)
        es = iki[["arac_grubu", "kusurlu_F1"]].copy()
        karsi = es.groupby([iki.yil, iki.kaza_id]).transform(lambda s: s.iloc[::-1].values)
        for c in karsi.columns:
            iki[f"karsi_{c}"] = karsi[c].values
        iki = iki.drop(columns=["_surucu", "_bilinmiyor"])
        iki.to_parquet(PROC / "cift.parquet", index=False)

        uyg = {f: int(iki[iki[f"uygun_{f}"]].groupby(["yil", "kaza_id"]).ngroups)
               for f in ["F1", "F2", "F3", "F4", "F5", "F6"]}
        lg.add("eligible crashes by definition: " + ", ".join(f"{k}={v:,}" for k, v in uyg.items()))
        check_counts(n_cift=uyg["F1"])


if __name__ == "__main__":
    main()
