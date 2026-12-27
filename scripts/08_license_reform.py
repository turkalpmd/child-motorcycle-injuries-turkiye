"""The 2016 change in the motorcycle licensing age: triple difference, event study, and sensitivity analyses.

Riders aged 16 vs 14-15 years, motorcycles vs other road-user modes, before vs after January 2016 (2013-2019 data).
Sensitivity: negative binomial model, single control modes, placebo age and placebo date, extension to 2025, joint test of
pre-reform trends, other reference years, relative-magnitude bounds, and randomization inference. Descriptive first stage:
share of crash-involved riders aged 16 and 17 years who held a license."""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.io import log_block, read_layer, write_table
from motorx.reform import FE, MODLAR, YASLAR, b_satir, fit, panel


def main():
    with log_block("08_license_reform") as lg:
        k = read_layer("kisi_feat", columns=["yas", "rol", "arac_grubu", "sonuc", "ay_donem", "belgesiz", "yil"])
        k = k[k.yas.isin(YASLAR) & k.sonuc.isin(["Ölü", "Yaralı"])].copy()
        k["mod"] = np.select(
            [(k.rol == "Sürücü") & k.arac_grubu.eq("Motosiklet/moped"), k.rol.eq("Yaya"),
             (k.rol == "Sürücü") & k.arac_grubu.eq("Bisiklet"), k.rol.eq("Yolcu")],
            MODLAR, default="diger")
        k = k[k["mod"] != "diger"]
        k["yas"] = k.yas.astype(int)

        p = panel(k, "2013-01", "2019-12")
        p["d"] = ((p.yas == 16) & (p["mod"] == "moto_surucu") & (p.ay_donem >= "2016-01")).astype(int)
        lg.add(f"panel: {len(p)} cells, casualties {p.n.sum():,}")
        rows = []
        r = fit(p, "d")
        rows.append(b_satir("Ana model: Poisson, tüm kontrol modları, 2013-2019", r, "d"))
        lg.add(f"IRR {rows[-1]['irr']:.3f} (95% {rows[-1]['alt95']:.3f}-{rows[-1]['ust95']:.3f}; "
               f"90% {rows[-1]['alt90']:.3f}-{rows[-1]['ust90']:.3f}); equivalent: {rows[-1]['tost_esdeger']}")
        # negative binomial, dispersion from the Pearson statistic
        mu = r.fittedvalues
        alpha = max(1e-6, float(((p.n - mu) ** 2 - mu).sum() / (mu ** 2).sum()))
        rnb = fit(p, "d", sm.families.NegativeBinomial(alpha=alpha))
        rows.append(b_satir(f"Duyarlılık: negatif binom (α={alpha:.3f})", rnb, "d"))
        # single control modes
        for km in ["yaya", "bisiklet_surucu", "yolcu"]:
            q = p[p["mod"].isin(["moto_surucu", km])]
            rows.append(b_satir(f"Duyarlılık: yalnız {km} kontrol", fit(q, "d"), "d"))
        # car passengers only as controls (a motorcycle passenger may become a rider at 16)
        ko = k[(k["mod"] != "yolcu") | k.arac_grubu.eq("Otomobil")]
        q = panel(ko, "2013-01", "2019-12")
        q["d"] = ((q.yas == 16) & (q["mod"] == "moto_surucu") & (q.ay_donem >= "2016-01")).astype(int)
        q = q[q["mod"].isin(["moto_surucu", "yolcu"])]
        rows.append(b_satir("Duyarlılık: yalnız otomobil yolcusu kontrol", fit(q, "d"), "d"))

        # placebo age and placebo date
        q = p[p.yas.isin([14, 15])].copy()
        q["d_pl"] = ((q.yas == 15) & (q["mod"] == "moto_surucu") & (q.ay_donem >= "2016-01")).astype(int)
        x = b_satir("Plasebo yaş: 15 vs 14 × motosiklet × 2016+", fit(q, "d_pl"), "d_pl")
        rows.append(x)
        q = panel(k, "2013-01", "2015-12")
        q["d_pl"] = ((q.yas == 16) & (q["mod"] == "moto_surucu") & (q.ay_donem >= "2014-01")).astype(int)
        x = b_satir("Plasebo tarih: 2014-01 (yalnız 2013-2015)", fit(q, "d_pl"), "d_pl")
        rows.append(x)

        # extension to 2025
        q = panel(k, "2013-01", "2025-12")
        q["d"] = ((q.yas == 16) & (q["mod"] == "moto_surucu") & (q.ay_donem >= "2016-01")).astype(int)
        rows.append(b_satir("İkincil: 2013-2025 (betimsel)", fit(q, "d"), "d"))
        t = pd.DataFrame(rows)
        write_table(t.round(4), "reform_ddd")
        lg.add(t[["analiz", "irr", "alt95", "ust95", "alt90", "ust90", "tost_esdeger"]].round(3).to_string(index=False))

        # event study, reference 2015
        p["yil"] = p.ay_donem.str[:4].astype(int)
        for y in [2013, 2014, 2016, 2017, 2018, 2019]:
            p[f"e{y}"] = ((p.yas == 16) & (p["mod"] == "moto_surucu") & (p.yil == y)).astype(int)
        terim = " + ".join(f"e{y}" for y in [2013, 2014, 2016, 2017, 2018, 2019])
        re_ = fit(p, terim)
        ev = pd.DataFrame([dict(yil=y, irr=np.exp(re_.params[f"e{y}"]),
                                alt95=np.exp(re_.params[f"e{y}"] - 1.96 * re_.bse[f"e{y}"]),
                                ust95=np.exp(re_.params[f"e{y}"] + 1.96 * re_.bse[f"e{y}"]))
                           for y in [2013, 2014, 2016, 2017, 2018, 2019]] + [dict(yil=2015, irr=1, alt95=1, ust95=1)])
        write_table(ev.sort_values("yil").round(4), "reform_olay")
        lg.add(ev.sort_values("yil").round(3).to_string(index=False))

        # joint test of pre-reform trends, other reference years, and relative-magnitude bounds
        on = ["e2013", "e2014"]
        wt = re_.wald_test(np.eye(len(re_.params))[[list(re_.params.index).index(e) for e in on]], scalar=True)
        sonra = ["e2016", "e2017", "e2018", "e2019"]
        v = pd.Series(0.0, index=re_.params.index); v[sonra] = 1 / len(sonra)
        ek = []
        for ref, w_ref in [("2015", {}), ("2014", {"e2014": 1}), ("2013", {"e2013": 1}),
                           ("2013-2015 ortalaması", {"e2013": 1 / 3, "e2014": 1 / 3})]:
            u = v.copy()
            for kk, a in w_ref.items():
                u[kk] -= a
            b, se = float(u @ re_.params), float(np.sqrt(u @ re_.cov_params() @ u))
            ek.append(dict(analiz=f"Reform sonrası ortalama, referans {ref}", irr=np.exp(b),
                           alt95=np.exp(b - 1.96 * se), ust95=np.exp(b + 1.96 * se)))
        # Rambachan-Roth relative magnitudes (M = 1): the yearly deviation after the reform is at most the largest
        # year-to-year change before it; the bound for the mean effect is mean(k) x M
        ard = np.diff(np.r_[re_.params["e2013"], re_.params["e2014"], 0.0])
        mbar = float(np.abs(ard).max())
        b, se = float(v @ re_.params), float(np.sqrt(v @ re_.cov_params() @ v))
        yay = mbar * np.mean(np.arange(1, len(sonra) + 1))
        ek.append(dict(analiz="Göreli büyüklük sınırı (Rambachan-Roth, M̄ = 1, birikimli; tanımlanan küme)", irr=np.exp(b),
                       alt95=np.exp(b - yay), ust95=np.exp(b + yay)))
        ek.append(dict(analiz="Göreli büyüklük sınırı (Rambachan-Roth, M̄ = 1, birikimli; ± örnekleme hatası)", irr=np.exp(b),
                       alt95=np.exp(b - yay - 1.96 * se), ust95=np.exp(b + yay + 1.96 * se)))
        ek.append(dict(analiz="Ön eğilim ortak Wald testi (2013, 2014 = 0)", irr=np.nan, alt95=np.nan, ust95=np.nan,
                       p=float(wt.pvalue)))
        write_table(pd.DataFrame(ek).round(4), "reform_ontrend")
        lg.add(pd.DataFrame(ek).round(3).to_string(index=False))

        # randomization inference: placebo terms with the actual reform term kept in the model
        b0 = r.params["d"]; pl = []
        for yas in YASLAR:
            for tarih in pd.period_range("2014-01", "2018-12", freq="6M").astype(str):
                if yas == 16 and tarih >= "2016-01":
                    continue
                q = p.copy()
                q["dp"] = ((q.yas == yas) & (q["mod"] == "moto_surucu") & (q.ay_donem >= tarih)).astype(int)
                try:
                    pl.append(dict(yas=yas, tarih=tarih, b=smf.glm(f"n ~ {FE} + d + dp", q,
                                                                   family=sm.families.Poisson()).fit().params["dp"]))
                except Exception:
                    pass
        pl = pd.DataFrame(pl)
        ri_p = float((1 + (np.abs(pl.b) >= abs(b0) - 1e-12).sum()) / (len(pl) + 1))   # conservative P value
        write_table(pl.round(4), "reform_ri")
        lg.add(f"randomization inference: {len(pl)} placebos, p = {ri_p:.3f}")

        # first stage (descriptive)
        f1 = read_layer("arac_feat", columns=["yil", "surucu_yas", "belge", "arac_grubu", "surucu_var"])
        f1 = f1[f1.arac_grubu.eq("Motosiklet/moped") & f1.surucu_var & f1.surucu_yas.isin([16, 17])
                & f1.belge.isin(["Var", "Yok"])]
        fs = f1.groupby(["yil", "surucu_yas"]).belge.apply(lambda s: 100 * (s == "Var").mean()).unstack()
        fs.columns = [f"belgeli_pct_{int(c)}_yas" for c in fs.columns]
        write_table(fs.reset_index().round(1), "reform_ilk_asama")
        lg.add(fs.round(1).to_string())


if __name__ == "__main__":
    main()
