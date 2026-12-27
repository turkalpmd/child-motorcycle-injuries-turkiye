"""Paths, study constants, and province names."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data"))
RAW = DATA / "police_csv"
EXTERNAL = DATA / "external"
PROC = DATA / "processed"
OUTPUT = Path(os.environ.get("OUTPUT_DIR", ROOT / "output"))
TABLES = OUTPUT / "tables"
FIGURES = OUTPUT / "figures"
LOGS = OUTPUT / "logs"

for _p in (PROC, TABLES, FIGURES, LOGS):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42

MOTO_CLASSES = ("Motosiklet", "Motorlu Bisiklet")          # motorcycles and mopeds
ESKUTER = "Elektrikli Skuter"
BBOX = dict(lon=(25.5, 45.0), lat=(35.5, 42.5))            # limits of valid coordinates

# Record counts reported in the article; the pipeline stops if a layer does not match.
EXPECTED = dict(n_kaza=2_217_039, n_arac=3_679_279, n_kisi=5_299_741, n_cift=716_068)

# Province names in the order of the plate codes (1-81)
PLATE = ["ADANA","ADIYAMAN","AFYONKARAHISAR","AGRI","AMASYA","ANKARA","ANTALYA","ARTVIN",
"AYDIN","BALIKESIR","BILECIK","BINGOL","BITLIS","BOLU","BURDUR","BURSA","CANAKKALE","CANKIRI",
"CORUM","DENIZLI","DIYARBAKIR","EDIRNE","ELAZIG","ERZINCAN","ERZURUM","ESKISEHIR","GAZIANTEP",
"GIRESUN","GUMUSHANE","HAKKARI","HATAY","ISPARTA","MERSIN","ISTANBUL","IZMIR","KARS","KASTAMONU",
"KAYSERI","KIRKLARELI","KIRSEHIR","KOCAELI","KONYA","KUTAHYA","MALATYA","MANISA","KAHRAMANMARAS",
"MARDIN","MUGLA","MUS","NEVSEHIR","NIGDE","ORDU","RIZE","SAKARYA","SAMSUN","SIIRT","SINOP","SIVAS",
"TEKIRDAG","TOKAT","TRABZON","TUNCELI","SANLIURFA","USAK","VAN","YOZGAT","ZONGULDAK","AKSARAY",
"BAYBURT","KARAMAN","KIRIKKALE","BATMAN","SIRNAK","BARTIN","ARDAHAN","IGDIR","YALOVA","KARABUK",
"KILIS","OSMANIYE","DUZCE"]
IL_ADI = {i + 1: ad for i, ad in enumerate(PLATE)}
