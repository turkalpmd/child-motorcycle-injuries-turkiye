"""Solar elevation and the UTC offset in force in Turkiye."""
from __future__ import annotations
import numpy as np, pandas as pd

def solar_elevation(dates: pd.Series, hours: pd.Series, lat: pd.Series, lon: pd.Series,
                    tz_offset: float | pd.Series = 3.0) -> pd.Series:
    """Solar elevation in degrees (NOAA approximation). `hours` is local decimal time and `tz_offset` the UTC offset."""
    d = pd.to_datetime(dates)
    doy = d.dt.dayofyear.to_numpy(float)
    h = pd.to_numeric(hours, errors="coerce").to_numpy(float)
    la = np.radians(pd.to_numeric(lat, errors="coerce").to_numpy(float))
    lo = pd.to_numeric(lon, errors="coerce").to_numpy(float)
    tz = np.full_like(h, float(tz_offset)) if np.isscalar(tz_offset) else np.asarray(tz_offset, float)

    g = 2 * np.pi / 365.0 * (doy - 1 + (h - 12) / 24.0)
    eqtime = 229.18 * (0.000075 + 0.001868*np.cos(g) - 0.032077*np.sin(g)
                       - 0.014615*np.cos(2*g) - 0.040849*np.sin(2*g))
    decl = (0.006918 - 0.399912*np.cos(g) + 0.070257*np.sin(g)
            - 0.006758*np.cos(2*g) + 0.000907*np.sin(2*g)
            - 0.002697*np.cos(3*g) + 0.00148*np.sin(3*g))
    time_offset = eqtime + 4.0 * lo - 60.0 * tz
    tst = h * 60.0 + time_offset
    ha = np.radians(tst / 4.0 - 180.0)
    cosz = np.sin(la)*np.sin(decl) + np.cos(la)*np.cos(decl)*np.cos(ha)
    return pd.Series(np.degrees(np.arcsin(np.clip(cosz, -1, 1))), index=pd.Index(range(len(h))))

DST_SON = pd.Timestamp("2016-09-07")

def _son_pazar(yil: int, ay: int) -> pd.Timestamp:
    """Last Sunday of a month."""
    son = pd.Timestamp(year=yil, month=ay, day=1) + pd.offsets.MonthEnd(0)
    return son - pd.Timedelta(days=(son.dayofweek - 6) % 7)

def tz_offset_tr(dates) -> pd.Series:
    """UTC offset on each date: 2 or 3 h until September 7, 2016 (daylight saving time), permanently 3 h afterwards."""
    d = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    off = pd.Series(3.0, index=d.index)
    eski = d < DST_SON
    if eski.any():
        yillar = d[eski].dt.year.unique()
        basla = {y: _son_pazar(y, 3) for y in yillar}
        bitir = {y: _son_pazar(y, 10) for y in yillar}
        yaz = d[eski].map(lambda t: basla[t.year] <= t < bitir[t.year])
        off.loc[eski] = np.where(yaz, 3.0, 2.0)
    return off
