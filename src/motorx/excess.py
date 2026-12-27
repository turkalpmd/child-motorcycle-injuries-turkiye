"""Comparative interrupted time series: share model and excess events.

In each cell, M (motorcycle-involved series) and N (control series, crashes without a motorcycle) are modeled as
M ~ Binomial(M + N, pi). Shocks common to both series (mobility, economy, recording) cancel in the odds. The model is
fitted to the baseline period only,
    logit(pi) = level + linear trend (+ calendar month) (+ province),
and extrapolated to the later period:
    expected = N * exp(eta),  excess = sum(M - expected),  O/E = sum(M) / sum(expected)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import patsy


def _tasarim(df, formul):
    return patsy.dmatrix(formul, df, return_type="dataframe")


def pearson_olcek(model, taban=1.0):
    """Quasi-likelihood scale: Pearson chi-square / residual df (at least `taban`). The scale="X2" option of statsmodels is
    not used because it is computed on proportions for two-column binomial counts."""
    r = model.fit()
    return max(taban, float(r.pearson_chi2 / r.df_resid))


def fit_share(df, m, n, formul, taban, cluster=None, offset=None):
    """Binomial share model fitted to the baseline rows (`taban`: boolean mask), with optional clustered SE and offset."""
    d = df[taban & ((df[m] + df[n]) > 0)]
    X = _tasarim(d, formul)
    y = np.column_stack([d[m].to_numpy(float), d[n].to_numpy(float)])
    mod = sm.GLM(y, X, family=sm.families.Binomial(),
                 offset=None if offset is None else d[offset].to_numpy(float))
    if cluster is not None:
        r = mod.fit(scale=pearson_olcek(mod, 0.0), cov_type="cluster", cov_kwds={"groups": d[cluster].to_numpy()})
    else:
        r = mod.fit(scale=pearson_olcek(mod, 0.0))
    return r, X.design_info


def karsi_olgusal(r, design_info, df, n, offset=None):
    """Expected M for every row, N * exp(eta)."""
    X = patsy.build_design_matrices([design_info], df, return_type="dataframe")[0]
    eta = X.to_numpy() @ r.params.to_numpy()
    if offset is not None:
        eta = eta + df[offset].to_numpy(float)
    return df[n].to_numpy(float) * np.exp(eta)


def ozet(df, m, mcf, pencere):
    """Observed, expected, excess, and O/E ratio in a window."""
    w = pencere.to_numpy() if hasattr(pencere, "to_numpy") else pencere
    obs, cf = df[m].to_numpy(float)[w].sum(), np.asarray(mcf)[w].sum()
    return obs, cf, obs - cf, obs / cf


def il_blok_bootstrap(df, m, n, formul, taban, pencereler, il="il_kodu", B=999, seed=42,
                      grup=None, offset=None):
    """Province-block bootstrap: provinces are resampled with replacement and the baseline model is refitted.
    `pencereler`: {name: boolean mask}. Returns B x 2 arrays (excess, O/E). The excess is scaled to the observed national total,
    because the composition of provinces changes between replicates."""
    rng = np.random.default_rng(seed)
    iller = df[il].unique()
    obs_tam = {ad: df[m].to_numpy(float)[pm.to_numpy()].sum() for ad, pm in pencereler.items()}
    gr = {k: g.index.to_numpy() for k, g in df.groupby(il)}
    out = {k: [] for k in pencereler}
    gdeg = np.sort(df[grup].unique()) if grup else None
    gobs = df.groupby(grup)[m].sum().reindex(gdeg).to_numpy(float) if grup else None
    gser = []
    for b in range(B):
        sec = rng.choice(iller, size=len(iller), replace=True)
        parca = []
        for j, k in enumerate(sec):
            g = df.loc[gr[k]].copy()
            g["_il_b"] = j
            parca.append(g)
        d = pd.concat(parca, ignore_index=False)
        idx = d.index
        d = d.reset_index(drop=True)
        f = formul.replace(f"C({il})", "C(_il_b)")
        tb = taban.loc[idx].to_numpy()
        try:
            r, di = fit_share(d, m, n, f, pd.Series(tb, index=d.index), offset=offset)
        except Exception:
            continue
        mcf = karsi_olgusal(r, di, d, n, offset=offset)
        for ad, pm in pencereler.items():
            w = pm.loc[idx].to_numpy()
            obs, cf = d[m].to_numpy(float)[w].sum(), mcf[w].sum()
            out[ad].append((obs_tam[ad] * (1 - cf / obs), obs / cf))
        if grup:
            t = pd.DataFrame({"g": d[grup].to_numpy(), "o": d[m].to_numpy(float), "c": mcf})
            t = t.groupby("g")[["o", "c"]].sum().reindex(gdeg)
            gser.append((t.c / t.o).to_numpy() * gobs)
    res = {k: np.array(v) for k, v in out.items()}
    if grup:
        res["_grup"] = (gdeg, np.array(gser))
    return res


B_YIL = 100_000      # draws for national annual models with a short baseline


def cok_cek(ortalama, kov, B, rng, sd=None):
    """Draws of the coefficients: multivariate normal, or multivariate t with `sd` degrees of freedom when the scale is
    estimated from few baseline years."""
    ortalama, kov = np.asarray(ortalama, float), np.asarray(kov, float)
    if sd is None:
        return rng.multivariate_normal(ortalama, kov, size=B)
    z = rng.multivariate_normal(np.zeros(len(ortalama)), kov, size=B)
    return ortalama + z / np.sqrt(rng.chisquare(sd, size=B) / sd)[:, None]


def parametrik_ciz(r, design_info, df, m, n, pencere, B=999, seed=42, sd=None):
    """Parametric draws for a single national series. Returns a B x 2 array (excess, O/E)."""
    rng = np.random.default_rng(seed)
    X = patsy.build_design_matrices([design_info], df, return_type="dataframe")[0].to_numpy()
    beta = cok_cek(r.params.to_numpy(), r.cov_params().to_numpy(), B, rng, sd=sd)
    w = pencere.to_numpy() if hasattr(pencere, "to_numpy") else np.asarray(pencere)
    mcf = df[n].to_numpy(float)[:, None] * np.exp(X @ beta.T)
    obs = df[m].to_numpy(float)[w].sum()
    cf = mcf[w].sum(axis=0)
    return np.column_stack([obs - cf, obs / cf])


def ciz_ozet(cekilis, nokta, tek_yon="greater"):
    """Point estimate, 95% interval, and 1-sided P value from the draws."""
    fz, rr = cekilis[:, 0], cekilis[:, 1]
    B = len(rr)
    p_rr = (1 + np.sum(rr <= 1)) / (B + 1) if tek_yon == "greater" else np.nan
    return dict(fazla=nokta[0], fazla_alt=np.percentile(fz, 2.5), fazla_ust=np.percentile(fz, 97.5),
                rrr=nokta[1], rrr_alt=np.percentile(rr, 2.5), rrr_ust=np.percentile(rr, 97.5),
                p_tek_yonlu=p_rr, B=B)
