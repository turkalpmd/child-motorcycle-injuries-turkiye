"""Read the police crash files (semicolon-separated CSV) and write 3 linked tables.

kaza  1 row per crash                          key (yil, kaza_id)
arac  1 row per vehicle with its driver        key (yil, arac_id), linked to kaza
yoya  1 row per passenger or pedestrian        key (yil, kisi_id), linked to arac and kaza

Identifiers are unique only within a year, so every join uses the year and the identifier."""
import os
import sys
import unicodedata

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pv

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.config import PROC, RAW
from motorx.io import log_block

NA_TOKENS = {"NULL", "", ".", "NaN"}

FILES = {  # file-name patterns
    "kaza": "KAZA*.csv", "arac": "ARA*.csv", "yoya": "YOYA*.csv",
}
RENAME = {  # source name -> common name
    "Kazayılı": "yil", "Kazaıd": "kaza_id", "KazaIdeski": "kaza_id",
    "AracIdeski": "arac_id", "Aracıd": "arac_id", "Yoyaıd": "kisi_id",
}
# numeric columns, by prefix and by exact name
NUM_PREFIX = {"kaza": ("SONUC_", "SB_", "TOPLAM_"), "arac": ("Surucu_",), "yoya": ()}
NUM_EXACT = {
    "kaza": {"KazaAyı", "KazaGünü", "KazaSaati", "KazaDakika", "KazaXKoordinat",
             "KazaYKoordinat", "YolunYasalHızLimiti", "YolSeritSayisi",
             "YolSeritGenisligi", "Kazaİl", "Büyük_Sehirmi", "KazaMi_Yanmali"},
    "arac": {"Sürücü_Yası", "Sürücü_YaralıToplam", "AracModelYılı"},
    "yoya": {"Yoya_KazaYeriÖlü", "Yoya_KazeYeriYaralı", "Yoya_ÖlüToplam",
             "Yoya_YaralıToplam", "Yoya_SB_Ölü", "Yoya_SB_Yaralı", "YoyaYaşı"},
}


def read_csv(path):
    """Read one file with every column as text and Unicode-normalized names."""
    tbl = pv.read_csv(path,
        read_options=pv.ReadOptions(encoding="utf-8"),
        parse_options=pv.ParseOptions(delimiter=";", quote_char='"', newlines_in_values=True),
        convert_options=pv.ConvertOptions(strings_can_be_null=False))
    tbl = tbl.cast(pa.schema([pa.field(unicodedata.normalize("NFC", n.lstrip("﻿")), pa.string())
                              for n in tbl.column_names]))
    return tbl


def tidy(df, kind):
    """Harmonize identifiers, set empty codes to missing, and convert numeric columns."""
    df = df.rename(columns={unicodedata.normalize("NFC", k): v for k, v in RENAME.items()})
    obj = df.select_dtypes("object")
    df[obj.columns] = obj.apply(lambda s: s.str.strip()).replace(list(NA_TOKENS), np.nan)
    for c in df.columns:
        if c in NUM_EXACT[kind] or any(c.startswith(p) for p in NUM_PREFIX[kind]):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("yil", "kaza_id", "arac_id", "kisi_id"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int32")
    return df


def main():
    with log_block("01_ingest") as lg:
        tabs = {}
        for kind, pattern in FILES.items():
            parts = [read_csv(f).to_pandas() for f in sorted(RAW.glob(pattern))]
            tabs[kind] = tidy(pd.concat(parts, ignore_index=True), kind)
            lg.add(f"{kind:5s} {len(tabs[kind]):>9,} rows x {tabs[kind].shape[1]} columns")
        kaza, arac, yoya = tabs["kaza"], tabs["arac"], tabs["yoya"]

        kaza["tarih"] = pd.to_datetime(kaza["KazaTarihi"], format="%Y%m%d", errors="coerce")
        kaza["boylam"], kaza["enlem"] = kaza["KazaXKoordinat"], kaza["KazaYKoordinat"]
        arac["motosiklet"] = arac["AracCinsi"].isin({"3-Motorlu Bisiklet", "4-Motosiklet"})
        arac["surucu_yas"] = arac["Sürücü_Yası"].where(~arac["Sürücü_Yası"].isin([0, 99]))
        yoya["yas"] = yoya["YoyaYaşı"].where(~yoya["YoyaYaşı"].isin([0, 99]))
        yoya["rol"] = yoya["Yoya_Kazazede"].str.replace(r"^\d-", "", regex=True)

        for name, df in tabs.items():
            df.to_parquet(PROC / f"{name}.parquet", index=False)


if __name__ == "__main__":
    main()
