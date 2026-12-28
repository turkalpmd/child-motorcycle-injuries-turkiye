# Child motorcycle injuries in Türkiye, 2013-2025: analysis code

Analysis code for the article *Injuries and Deaths Among Children During a National Shift Toward Motorcycles in Türkiye*.

The repository contains code only. It has no crash records, no derived data, and no result tables.

## Data

**Police crash records (not included).** The analyses use individual crash, vehicle, and casualty records of all injury crashes recorded by the police in 2013-2025. The Traffic Directorate of the General Directorate of Security (Emniyet Genel Müdürlüğü, Ankara) provided them under a data-use agreement, and the authors cannot share them. Requests should be directed to the General Directorate of Security. The code expects the 10 semicolon-separated CSV files of that extract (crashes, vehicles with drivers, passengers and pedestrians).

**Public statistics (not included; free to download).** The Turkish Statistical Institute (TurkStat, https://data.tuik.gov.tr) and Eurostat (https://ec.europa.eu/eurostat) publish these.

| File in `data/external/` | Content | Source |
|---|---|---|
| `nufus_il_yas.csv` | Year-end population by province, age group, and sex, all ages (`yil`, `il_kodu`, `yas_grubu`, `cinsiyet`, `nufus`) | TurkStat |
| `nufus_il_cocuk.csv` | Year-end population by province and age group 0-4, 5-9, 10-14, 15-17 (`yil`, `il_kodu`, `yas_grubu`, `nufus`) | TurkStat |
| `motosiklet_parki_il.csv` | Year-end registered vehicles by province and type (`yil`, `il_kodu`, `arac_turu`, `adet`) | TurkStat |
| `motosiklet_parki_aylik.csv` | Monthly new registrations by type (`yil`, `arac_turu`, `yeni_kayit`) | TurkStat |
| `eurostat_road_eqr_mopeds.csv`, `eurostat_road_eqr_motors.csv` | New registrations of mopeds, and of motorcycles by engine size | Eurostat |
| `raw_tuik/DF_TRAFIK_KAZA_OLU_YARALI_V2.jsonstat.json` | National crashes and deaths | TurkStat |
| `raw_tuik/DF_TRAFIK_KAZA_OLUMLU_YARALANMALI_KAZA_SURUCU_V2.jsonstat.json` | Vehicles and drivers in casualty crashes | TurkStat |
| `raw_tuik/DF_TRAFIK_KAZA_INCINEBILIR_YOL_KULLANICI_PAY_V1.jsonstat.json` | Deaths of vulnerable road users | TurkStat |
| `raw_tuik/DF_UH_BH_KISI_BASI.jsonstat.json` | Gross domestic product per person by province | TurkStat |

## Running the code

Python 3.12 with the packages in `requirements.txt`.

```bash
pip install -r requirements.txt
# data/police_csv/   the police CSV files
# data/external/     the public statistics listed above
./run_all.sh         # or ./run_all.sh 08 to start at script 08
```

`DATA_DIR` and `OUTPUT_DIR` can point to folders outside the repository. Data layers go to `DATA_DIR/processed`, and tables, figures, and logs go to `OUTPUT_DIR`. Both default to folders that git ignores. A full run takes about 12 minutes on a laptop and needs about 8 GB of memory. Random draws use a fixed seed, but intervals based on 999 draws can still differ slightly between computers or library versions because they depend on the linear algebra library. The run stops if the record counts differ from those in the article (`05_checks.py`).

## Scripts

| Script | Content | In the article |
|---|---|---|
| `01_ingest` to `04_driver_pairs` | Raw files to linked tables; crash, vehicle, and person layers; derived variables; driver pairs of 2-vehicle crashes | eTable 2 |
| `05_checks`, `06_panel` | Record counts and linkage; province x month panel | |
| `07_observed_expected` | Observed vs expected child casualties and deaths | Results text |
| `08_license_reform` | 2016 change in the licensing age | eTable 18, eFigure 4 |
| `09_at_fault` | Odds of being at fault, 6 fault definitions | Results text |
| `10_negative_control` | Negative control for license status | Supplement text |
| `11_police_coverage` | Police share of national counts | Supplement text |
| `12_registrations_income` | New registrations; income by province | Text; input to script 23 |
| `13_children_rates` | Casualties and deaths by age, sex, and role; rates by age and year | Table 1, eTable 5, Figure 1A |
| `14_fault_age_carriers` | Fault by age; age of the rider carrying a child | eTables 20 and 23, eFigure 5 |
| `15_sex_role` | Sex and role | eTable 7 |
| `16_passengers_single_age_fault` | Single year of age; fault definitions | eTables 16 and 21 |
| `17_age_year_completeness` | Age x year counts; completeness of fields | Figure 2A, eFigure 3, eTable 2 |
| `18_reform_by_license` | Licensing-age change by license status | eTable 19 |
| `19_child_adult_roles_rates` | Roles, comparison with adults, severity, rate ratios, license status | eTables 3, 9-11, 13, 15, 19, and 22; Figure 2B, eFigure 2 |
| `20_clinical_description` | Timing, vehicle, license, place of death, provinces | Table 1, eTables 12, 14, 17, and 24, Figure 1B, eFigure 6 |
| `21_all_child_deaths` | Child deaths in all crashes vs baseline trend | eTable 13 |
| `22_motorways` | Administrative changes; analyses without motorways | eTable 1 |
| `23_key_outcomes` | Counts, person-years, rates, and rate ratios; fleet; age x role | eTables 4, 6, and 8, Figure 3, eFigure 1 |
| `24_figures` | Figures 1 and 2, eFigures 2-6 | |
| `25_text_numbers` | Numbers cited in the text | |

Shared functions are in `src/motorx`: `excess.py` (observed vs expected models), `reform.py` (triple difference), `fault.py` (quasi-induced exposure), `nufus.py` (mid-year population), `geo.py` (solar elevation), and `io.py`, `theme.py`, `labels.py`, and `config.py`.

## Turkish names in the code

The source files are in Turkish, and many variable names follow them.

| Name | Meaning | Name | Meaning |
|---|---|---|---|
| `kaza`, `arac`, `kisi`, `yoya` | crash, vehicle, person, passenger or pedestrian | `yil`, `ay`, `il`, `saat` | year, month, province, hour |
| `kazazede` (`kz`) | casualty (injured or killed) | `olu`, `yarali` | killed, injured |
| `surucu`, `yolcu`, `yaya` | rider or driver, passenger, pedestrian | `yas`, `cinsiyet` | age, sex (`Erkek` male, `Kadin` female) |
| `s16alti`, `s1617` | rider younger than 16 y, rider aged 16-17 y | `cocuk`, `yetiskin` | child, adult |
| `mod_kaza`: `Motosiklet`, `Diğer`, `E-skuter` | motorcycle-involved, other, e-scooter only | suffixes `_M`, `_N`, `_E` | the same 3 crash series |
| `belge`: `Var`, `Yok` | license: yes, no | `belgesiz`, `bilinmiyor` | unlicensed, unknown |
| `kusurlu`, `uygun` | at fault, eligible pair | `alkol`, `tescilsiz`, `sigortasiz` | alcohol, unregistered, uninsured |
| `nufus`, `hiz`, `oran`, `kat` | population, rate, ratio, fold change | `alt`, `ust` | lower and upper confidence limit |
| `gozlenen`, `beklenen`, `fazla`, `rrr` | observed, expected, excess, observed/expected | `taban`, `egim`, `duz` | baseline, trend, no trend |
| `otoyol`, `kapsam`, `park` | motorway, coverage, registered fleet | `donem`, `yillik` | period, per year |
| `anahtar`, `deger`, `sayilar` | key, value, numbers | `karanlik`, `okul_donemi` | darkness, school term |

## License

The code is released under the MIT License (see `LICENSE`). The license does not cover the police records or the public statistics.
