"""Build the crash, vehicle, and person layers.

kaza_analiz  1 row per crash: time, place, road, environment, and outcome counts
arac_analiz  1 row per vehicle with its driver and the crash context
kisi         1 row per person: drivers, passengers, and pedestrians in 1 long table"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.config import BBOX, IL_ADI, PROC
from motorx.io import log_block, read_layer

AGE_BINS   = [0, 14, 15, 16, 17, 20, 24, 34, 44, 54, 64, 120]
AGE_LABELS = ["0-14", "15", "16", "17", "18-20", "21-24", "25-34", "35-44", "45-54", "55-64", "65+"]

ALKOLSUZ = {"Alkolsüz", "Dr-Alkolsüz"}
ALKOL_BANT = {"0.2 Pr. Küçük": "<0.2", "0.2-0.5 Pr": "0.2-0.5", "0.5 Pr. Küçük": "<0.5",
              "0.5-0.8 Pr": "0.5-0.8", "0.9-1.5 Pr": "0.9-1.5", "1.6-2.0 Pr": "1.6-2.0",
              "2.0 Pr. Büyük": ">2.0", "Dr-Alkollü": "Bant yok"}
KORUYUCU = {"4-Kask Takili": "Kask takılı", "5-Kask Takili Degil": "Kask yok",
            "6-Kaski Yok": "Kask yok", "1-Emniyet Kemeri Takili": "Kemer takılı",
            "2-Emniyet Kemeri Takili Degil": "Kemer yok",
            "3-Emniyet Kemeri Zorunlu Degil": "Kemer zorunlu değil"}
# parked vehicle without a driver
KISISIZ = {"4-Sürücü Yok(Araç Park Halinde)"}

kod = lambda s: s.str.extract(r"^(\d+)-", expand=False)
etiket = lambda s: s.str.replace(r"^\d+-\s*", "", regex=True).str.strip()


def yas_grubu(y):
    """Age groups."""
    return pd.cut(y, bins=AGE_BINS, labels=AGE_LABELS, right=True, include_lowest=True)


def _model_yili(arac):
    """Valid model year (codes such as 0 are set to missing)."""
    my = arac["AracModelYılı"]
    return my.where(my.between(1950, arac["yil"] + 1))


def moto_sinif(cinsi):
    """Motorcycle, moped, or e-scooter; other vehicles are missing."""
    return cinsi.map({"Motosiklet": "Motosiklet", "Motorlu Bisiklet": "Moped",
                      "Elektrikli Skuter": "E-skuter"})


def alkol(s):
    """Alcohol status and band."""
    durum = pd.Series(np.where(s.isin(ALKOLSUZ), "Alkolsüz",
                      np.where(s.isin(ALKOL_BANT), "Alkollü", "Bilinmiyor")), index=s.index)
    return durum, s.map(ALKOL_BANT)


def main():
    with log_block("02_layers") as lg:
        kaza, arac, yoya = read_layer("kaza"), read_layer("arac"), read_layer("yoya")

        # crashes
        k = pd.DataFrame({
            "yil": kaza.yil, "kaza_id": kaza.kaza_id, "tarih": kaza.tarih,
            "ay": kaza.tarih.dt.month, "ay_donem": kaza.tarih.dt.to_period("M").astype(str),
            "hafta_gunu": kaza.tarih.dt.dayofweek, "hafta_sonu": kaza.tarih.dt.dayofweek >= 5,
            "saat": kaza.KazaSaati, "dakika": kaza.KazaDakika,
            "il_kodu": kaza.Kazaİl, "ilce": kaza.Kazaİlce, "bolge": kaza.Bölgeler,
            "buyuksehir": kaza.Büyük_Sehirmi == 1, "yerlesim_yeri": etiket(kaza.KazaYerYeriDışı),
            "birim": kaza.BirimGrubu, "enlem": kaza.enlem, "boylam": kaza.boylam,
            "olus_turu": etiket(kaza.KazaOlusTürü), "gun_durumu": etiket(kaza.Gündurumu),
            "hava": etiket(kaza.Havadurumu), "yol_yuzeyi": etiket(kaza.YolunYüzeyi),
            "yol_tipi": etiket(kaza.YolunTipi), "yol_sinifi": etiket(kaza.YolunSınıfı),
            "hiz_limiti": kaza.YolunYasalHızLimiti, "serit_sayisi": kaza.YolSeritSayisi,
            "aydinlatma": kaza.Aydınlatma, "trafik_lambasi": kaza.Trflambası,
            "n_arac_beyan": etiket(kaza.KazaAracSayısı),
            "olu_kaza_yeri": kaza.SONUC_OLUTOPLAM, "olu_hastane": kaza.SB_ÖlüToplam,
            "olu": kaza.TOPLAM_OLU, "yarali": kaza.TOPLAM_YARALI,
            "olu_surucu": kaza.TOPLAM_OLUSURUCU, "olu_yolcu": kaza.TOPLAM_OLUYOLCU,
            "olu_yaya": kaza.TOPLAM_OLUYAYA,
            "yarali_surucu": kaza.TOPLAM_YARASURUCU, "yarali_yolcu": kaza.TOPLAM_YARAYOLCU,
            "yarali_yaya": kaza.TOPLAM_YARAYAYA,
        })
        g = arac.groupby(["yil", "kaza_id"]).agg(n_arac=("arac_id", "size"),
                                                 n_moto=("motosiklet", "sum"))
        k = k.join(g, on=["yil", "kaza_id"])
        k["n_yolcu_yaya"] = k.join(yoya.groupby(["yil", "kaza_id"]).size().rename("n"),
                                   on=["yil", "kaza_id"])["n"].fillna(0).astype(int)
        k["il_adi"] = k.il_kodu.map(IL_ADI)
        k["koord_ok"] = (k.boylam.between(*BBOX["lon"]) & k.enlem.between(*BBOX["lat"])
                         & ~((k.boylam.abs() < 1e-6) & (k.enlem.abs() < 1e-6))).fillna(False)
        k["olumlu"] = k.olu > 0
        k["tek_arac"] = k.n_arac == 1
        k["sadece_moto"] = k.n_arac == k.n_moto
        k["mortalite_takibi"] = k.yil >= 2015          # 30-day deaths are linked from 2015
        k.to_parquet(PROC / "kaza_analiz.parquet", index=False)

        # vehicles and drivers
        kb = k.set_index(["yil", "kaza_id"])[["tarih", "ay_donem", "il_kodu", "il_adi", "bolge",
                                              "buyuksehir", "yerlesim_yeri", "gun_durumu",
                                              "olus_turu", "n_arac", "olumlu", "koord_ok"]]
        al_durum, al_bant = alkol(arac.Sürücü_AlkolSonucu)
        a = pd.DataFrame({
            "yil": arac.yil, "kaza_id": arac.kaza_id, "arac_id": arac.arac_id,
            "arac_cinsi": etiket(arac.AracCinsi), "arac_cinsi_kod": kod(arac.AracCinsi),
            "motosiklet": arac.motosiklet, "model_yili": _model_yili(arac),
            "arac_yasi": arac.yil - _model_yili(arac),
            "tescil": etiket(arac.AracTescilTürü), "kullanim_amaci": etiket(arac.AracKullanımamacı),
            "hareket": etiket(arac.AracHareketi), "darbe_bolumu": etiket(arac.AracDarbeBölümü),
            "hasar": etiket(arac.AracHasarDerecesi), "sigorta": etiket(arac.AracSigortaDurumu),
            "yakit": etiket(arac.AracYakıtTürü), "yanma": etiket(arac.AracYanması),
            "surucu_yas": arac.surucu_yas, "surucu_cinsiyet": etiket(arac.Sürücü_Cinsiyet),
            "surucu_uyruk": arac.Sürücü_Tabiyet, "surucu_il": arac.Sürücü_İl,
            "surucu_ogrenim": etiket(arac.Sürücü_ÖgrenimDurumu),
            "belge": etiket(arac.Sürücü_BelgeVarYok), "ehliyet_sinifi": arac.Sürücü_EhliyetSınıfı,
            "alkol_durum": al_durum, "alkol_bant": al_bant,
            "koruyucu": arac.Sürücü_EmniyetKemeri.map(KORUYUCU),
            "kusur1": arac.Sürücü_Kusuru1, "kusur2": arac.Sürücü_Kusuru2,
            "sonuc_kaza_yeri": etiket(arac.Sürücü_KAZASONUCU),
            "surucu_var": ~arac.Sürücü_KAZASONUCU.isin(KISISIZ) & arac.Sürücü_KAZASONUCU.notna(),
            "olu_kaza_yeri": arac["Surucu_KazayeriÖlü"], "olu_hastane": arac["Surucu_SB_Ölü"],
            "olu": arac["Surucu_ÖlüToplam"], "yarali": arac["Sürücü_YaralıToplam"],
        })
        a["moto_sinif"] = moto_sinif(a.arac_cinsi)
        a["surucu_yas_grubu"] = yas_grubu(a.surucu_yas)
        a["kusurlu"] = (a.kusur1.notna() & (a.kusur1 != "Kusursuz")) | \
                       (a.kusur2.notna() & (a.kusur2 != "Kusursuz"))
        a = a.join(kb, on=["yil", "kaza_id"])
        a.to_parquet(PROC / "arac_analiz.parquet", index=False)

        # persons
        surucu = a.loc[a.surucu_var, ["yil", "kaza_id", "arac_id", "surucu_yas", "surucu_yas_grubu",
                                      "surucu_cinsiyet", "koruyucu", "alkol_durum", "alkol_bant",
                                      "kusurlu", "sonuc_kaza_yeri", "olu_kaza_yeri", "olu_hastane",
                                      "olu", "yarali", "arac_cinsi", "motosiklet", "moto_sinif"]].copy()
        surucu.columns = [c.replace("surucu_", "") for c in surucu.columns]
        surucu["rol"] = "Sürücü"
        surucu["kisi_id"] = pd.NA
        surucu["oturma_yeri"] = pd.NA

        yal_durum = pd.Series(np.where(yoya.Yaya_AlkolDurumu.isin(ALKOLSUZ) |
                                       yoya.YayaAlkolSonucu.isin(ALKOLSUZ), "Alkolsüz",
                              np.where(yoya.YayaAlkolSonucu.isin(ALKOL_BANT), "Alkollü",
                                       "Bilinmiyor")), index=yoya.index)
        yk1, yk2 = yoya.Yaya_Kusuru1.fillna(yoya.Yolcu_Kusuru1), yoya.Yaya_Kusuru2.fillna(yoya.Yolcu_Kusuru2)
        kisi_yy = pd.DataFrame({
            "yil": yoya.yil, "kaza_id": yoya.kaza_id, "arac_id": yoya.arac_id, "kisi_id": yoya.kisi_id,
            "rol": yoya.rol, "yas": yoya.yas, "yas_grubu": yas_grubu(yoya.yas),
            "cinsiyet": etiket(yoya.Yoya_Cinsiyet), "koruyucu": yoya.Yolcu_KemerKask.map(KORUYUCU),
            "alkol_durum": yal_durum, "alkol_bant": yoya.YayaAlkolSonucu.map(ALKOL_BANT),
            "kusurlu": (yk1.notna() & (yk1 != "Kusursuz")) | (yk2.notna() & (yk2 != "Kusursuz")),
            "sonuc_kaza_yeri": etiket(yoya.Yoya_Kazasonucu), "oturma_yeri": etiket(yoya.Yolcu_Yeri),
            "olu_kaza_yeri": yoya["Yoya_KazaYeriÖlü"], "olu_hastane": yoya["Yoya_SB_Ölü"],
            "olu": yoya["Yoya_ÖlüToplam"], "yarali": yoya["Yoya_YaralıToplam"],
        })
        # vehicle of the passenger; for pedestrians, the striking vehicle
        ac = a.drop_duplicates(["yil", "arac_id"]).set_index(["yil", "arac_id"])[["arac_cinsi", "motosiklet", "moto_sinif"]]
        kisi_yy = kisi_yy.join(ac, on=["yil", "arac_id"])

        kisi = pd.concat([surucu, kisi_yy], ignore_index=True)
        kisi["sonuc"] = np.select([kisi.olu == 1, kisi.yarali == 1, kisi.sonuc_kaza_yeri == "Saglam"],
                                  ["Ölü", "Yaralı", "Yaralanmamış"], default="Bilinmiyor")
        kisi["olum_yeri"] = np.select([kisi.olu_kaza_yeri == 1, kisi.olu_hastane == 1],
                                      ["Kaza yeri", "Hastane"], default=pd.NA)
        kisi = kisi.join(kb, on=["yil", "kaza_id"])
        kisi["kisi_uid"] = (kisi.yil.astype(str) + "_" + kisi.rol.str[0] + "_" +
                            kisi.kisi_id.fillna(kisi.arac_id).astype("Int64").astype(str))
        kisi.to_parquet(PROC / "kisi.parquet", index=False)
        lg.add(f"crashes {len(k):,}; vehicles {len(a):,}; persons {len(kisi):,}")


if __name__ == "__main__":
    main()
