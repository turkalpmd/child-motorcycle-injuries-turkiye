"""Within-crash matched quasi-induced exposure for 2-vehicle crashes with exactly 1 driver at fault.

Conditional logistic regression with the crash as stratum. With 1 at-fault driver per pair the conditional likelihood is
P(A at fault) = logit^-1((x_A - x_B) b), that is, logistic regression on covariate differences without an intercept.
Reference: licensed, sober car driver aged 35-54 years in daylight."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

MOD = {"Otomobil": "Otomobil", "Motosiklet": "Motosiklet/moped", "Motorlu Bisiklet": "Motosiklet/moped",
       "Kamyonet": "Kamyonet", "Kamyon": "Kamyon/çekici", "Çekici": "Kamyon/çekici",
       "Otobüs": "Otobüs/minibüs", "Minibüs": "Otobüs/minibüs", "Bisiklet": "Bisiklet",
       "Elektrikli Skuter": "E-skuter"}
MODLAR = ["Motosiklet/moped", "Kamyonet", "Kamyon/çekici", "Otobüs/minibüs", "Bisiklet", "E-skuter", "Diğer"]
YASG = ["<16", "16-17", "18-24", "25-34", "55-64", "65+"]          # reference: 35-54


def ozellik(d):
    """Indicator variables for each driver."""
    X = pd.DataFrame(index=d.index)
    mod = d.arac_cinsi.map(MOD).fillna("Diğer")
    for m in MODLAR:
        X[f"mod[{m}]"] = (mod == m).astype(float)
    y = d.surucu_yas
    yg = pd.cut(y, [-1, 15, 17, 24, 34, 54, 64, 120], labels=["<16", "16-17", "18-24", "25-34", "35-54", "55-64", "65+"])
    yg = yg.astype(str).where(y.notna(), "yaş bilinmiyor")
    for g in YASG + ["yaş bilinmiyor"]:
        X[f"yas[{g}]"] = (yg == g).astype(float)
    moto = (mod == "Motosiklet/moped").astype(float)
    for g in YASG:
        X[f"moto×yas[{g}]"] = moto * (yg == g)
    X["belge[Yok]"] = d.belge.eq("Yok").astype(float)
    X["belge[bilinmiyor]"] = (~d.belge.isin(["Var", "Yok"])).astype(float)
    X["alkol[Alkollü]"] = d.alkol_durum.eq("Alkollü").astype(float)
    X["alkol[bilinmiyor]"] = d.alkol_durum.eq("Bilinmiyor").astype(float)
    kar = d.karanlik.fillna(False).astype(float)
    for m in MODLAR:
        X[f"karanlık×mod[{m}]"] = kar * X[f"mod[{m}]"]
    X["erkek"] = d.surucu_cinsiyet.eq("Erkek").astype(float)
    return X


def fit_bt(c, uygun, kusurlu):
    """Fit the conditional model for one fault definition."""
    d = c[c[uygun]].sort_values(["yil", "kaza_id", "arac_id"])
    X = ozellik(d)
    A, B = X.iloc[0::2].to_numpy(), X.iloc[1::2].to_numpy()
    yA = d[kusurlu].iloc[0::2].to_numpy().astype(float)
    Z = pd.DataFrame(A - B, columns=X.columns)
    keep = Z.columns[(Z != 0).any()]
    r = sm.Logit(yA, Z[keep]).fit(disp=0, maxiter=200)
    return r, len(yA)


def kontrast(r, agirlik):
    """Linear combination {column: coefficient} to OR, 95% CI, and P value."""
    v = pd.Series(0.0, index=r.params.index)
    for k, a in agirlik.items():
        v[k] = a
    b = float(v @ r.params); se = float(np.sqrt(v @ r.cov_params() @ v))
    return np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), 2 * stats.norm.sf(abs(b / se))


def evalue(or_, alt, ust):
    """E-value for the OR and for the confidence limit closer to 1 (square-root approximation for a common outcome)."""
    def e(rr):
        rr = rr if rr >= 1 else 1 / rr
        return rr + np.sqrt(rr * (rr - 1))
    rr, lo, hi = np.sqrt(or_), np.sqrt(alt), np.sqrt(ust)
    sinir = 1.0 if lo <= 1 <= hi else (lo if rr > 1 else hi)
    return e(rr), e(sinir)


def holm(p):
    """Holm-adjusted P values."""
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj
