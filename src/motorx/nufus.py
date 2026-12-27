"""Mid-year population denominators from year-end population registers (TurkStat).

Mid-year population = mean of 2 consecutive year-end counts. Age 0 is not a reliable code in the crash records, so the
denominator for ages 1-4 years is four-fifths of the population aged 0-4 years; ages 1-17 = 1-4 + 5-9 + 10-14 + 15-17.
Adults (18 years and older) = all ages minus 0-17 years. Functions return a Series indexed by [*by, "yil"]."""
import pandas as pd

from .config import EXTERNAL

BIR_DORT = 4 / 5          # ages 1-4 / ages 0-4
_BY = {"il_kodu", "yas_grubu"}


def yil_ortasi(s):
    """Year-end counts to mid-year counts; the first year is dropped."""
    diger = [n for n in s.index.names if n != "yil"]
    w = s.unstack("yil") if diger else s.to_frame().T
    yillar = list(w.columns)
    assert yillar == list(range(min(yillar), max(yillar) + 1)), "years are not consecutive"
    o = ((w + w.shift(1, axis=1)) / 2).iloc[:, 1:]
    o.columns.name = "yil"
    if not diger:
        return o.iloc[0].rename("nufus")
    return o.stack().rename("nufus")


def _cocuk_ham():
    """Year-end child population by province, age group, and sex."""
    n = pd.read_csv(EXTERNAL / "nufus_il_cocuk.csv")
    n["nufus"] = n.nufus.astype(float)
    return n


def cocuk_nufus(by=(), etiket_0_4="1-4"):
    """Mid-year population aged 1-17 years, optionally by province or age group."""
    by = list(by)
    assert set(by) <= _BY, by
    n = _cocuk_ham()
    n.loc[n.yas_grubu.eq("0-4"), "nufus"] *= BIR_DORT
    n["yas_grubu"] = n.yas_grubu.replace({"0-4": etiket_0_4})
    return yil_ortasi(n.groupby(by + ["yil"]).nufus.sum())


def toplam_nufus(by=()):
    """Mid-year population of all ages, optionally by province."""
    by = list(by)
    assert set(by) <= {"il_kodu"}, by
    n = pd.read_csv(EXTERNAL / "nufus_il_yas.csv")
    n["nufus"] = n.nufus.astype(float)
    return yil_ortasi(n.groupby(by + ["yil"]).nufus.sum())


def yetiskin_nufus(by=()):
    """Mid-year population aged 18 years and older, optionally by province."""
    by = list(by)
    assert set(by) <= {"il_kodu"}, by
    c = _cocuk_ham().groupby(by + ["yil"]).nufus.sum()
    return (toplam_nufus(by) - yil_ortasi(c)).dropna().rename("nufus")
