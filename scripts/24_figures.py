"""Figures 1 and 2 and eFigures 2-6 (Figure 3 and eFigure 1 are drawn by 23_key_outcomes.py)."""
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motorx.config import FIGURES, TABLES
from motorx.io import save_fig
from motorx.theme import ETIKET_PT, genislik_sabitle, makale_stili

MM = 1 / 25.4
GEN = 170 * MM
OI = dict(turuncu="#E69F00", gokmavi="#56B4E9", yesil="#009E73", mavi="#0072B2", kirmizi="#D55E00",
          mor="#CC79A7", gri="#666666", siyah="#222222")
T = lambda ad: pd.read_csv(TABLES / f"t_{ad}.csv")


def etiket(axs, x=-0.14, y=1.08):
    """Panel letters."""
    for a, e in zip(axs, "ABCDEFGH"):
        a.text(x, y, e, transform=a.transAxes, fontsize=9, fontweight="bold", va="top")


def kaydet(fig, ad, sabit_mm=None):
    """Save as PNG, PDF, and TIFF."""
    if sabit_mm:
        genislik_sabitle(fig, sabit_mm)
    save_fig(fig, ad, dpi=600)
    fig.savefig(FIGURES / f"{ad}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{ad}.tiff", bbox_inches="tight", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def log_y(ax, ticks):
    """Logarithmic y-axis with plain tick labels."""
    ax.set_yscale("log")
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


S_ = lambda: pd.read_csv(TABLES / "t_jt_sayilar.csv").set_index("anahtar").deger


def efigure_3():
    """Child casualties by single year of age and year."""
    v = T("jf_cocuk_yas_yil")
    fig = plt.figure(figsize=(GEN, 80 * MM))
    a = fig.add_axes([0.075, 0.12, 0.795, 0.83])
    cax = fig.add_axes([0.885, 0.12, 0.012, 0.83])
    yas0 = int(v.yas.min())
    m = v.groupby(["yas", "yil"]).n.sum().unstack().reindex(range(yas0, 18)).fillna(0)
    cmap = sns.color_palette("rocket_r", as_cmap=True)
    im = a.imshow(m.to_numpy(), origin="lower", aspect="auto", cmap=cmap, norm=LogNorm(vmin=50, vmax=m.to_numpy().max()),
                  extent=[m.columns.min() - .5, m.columns.max() + .5, yas0 - .5, 17.5], interpolation="nearest")
    a.hlines(15.5, 2015.5, 2025.5, color="white", lw=.9, ls=(0, (3, 1.5)))
    a.axvline(2019.5, color="white", lw=.7, ls=":")
    a.set_xticks(range(2013, 2026)); a.set_yticks(range(2, 18, 2))
    a.set_ylabel("Age, y")
    for sp in a.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([50, 100, 200, 500, 1000, 2000, 5000, 10000])
    cb.set_ticklabels(["50", "100", "200", "500", "1,000", "2,000", "5,000", "10,000"])
    cb.ax.tick_params(labelsize=6, width=.5, length=2); cb.outline.set_linewidth(.4)
    cb.set_label("Child casualties per year (log scale)", fontsize=6.5, labelpad=2)
    kaydet(fig, "efigure_3")


def efigure_2():
    """Observed and expected child casualties by role."""
    s = S_()
    fig = plt.figure(figsize=(GEN, 72 * MM))
    ry3 = T("jt_rol_yillik")
    pan = [("Riders younger than 16 y", "s16alti", "surucu"), ("Riders aged 16-17 y", "s1617", "surucu"),
           ("Passengers (any vehicle)", "tum_yolcu", "tum_yolcu"), ("Pedestrians", "yaya", "yaya")]
    us = lambda v_: f"{v_:.2f}"
    eks = []
    for i, (ad, rol, yrol) in enumerate(pan):
        b = fig.add_axes([0.075 + i * 0.235, 0.16, 0.19, 0.70])
        eks.append(b)
        ser = lambda tb_, k_, rol=rol: ry3[ry3.rol.eq(rol) & ry3.taban.eq(tb_)].set_index("yil")[k_].astype(float) / 1000
        gz, bk, bd = ser("egim", "gozlenen"), ser("egim", "beklenen"), ser("duz", "beklenen")
        fz = [s[f"jt_c_{rol}_egim_fazla{e}"] for e in ("", "_alt", "_ust")]
        b.fill_between(gz.index[gz.index >= 2019], bk[bk.index >= 2019], gz[gz.index >= 2019], color=OI["kirmizi"],
                       alpha=.16, lw=0)
        b.plot(bd.index, bd, color=OI["gri"], lw=.9, ls=(0, (1, 1.2)))
        b.plot(bk.index, bk, color=OI["siyah"], lw=.9, ls=(0, (3, 1.5)))
        b.plot(gz.index, gz, "o-", color=OI["kirmizi"], ms=2.3, lw=1.3)
        b.axvline(2019.5, color=OI["gri"], lw=.6, ls=":")
        ust = float(gz.max()) * 1.62
        b.set_ylim(0, ust); b.set_xlim(2012.5, 2025.5)
        b.set_xticks([2013, 2016, 2019, 2022, 2025])
        zemin = dict(facecolor="white", edgecolor="none", pad=.6, alpha=.92)
        b.text(.03, .98, ad, transform=b.transAxes, fontsize=6.8, fontweight="bold", va="top", bbox=zemin)
        b.text(.03, .86, f"Excess 2020-2025: {fz[0]:,.0f}\n(95% CI {fz[1]:,.0f}-{fz[2]:,.0f})", transform=b.transAxes,
               fontsize=6, color=OI["kirmizi"], va="top", linespacing=1.1, bbox=zemin)
        b.text(.03, .66, f"O/E children {us(s[f'jt_c_{rol}_egim_rrr'])}\nO/E adults{' (all riders)' if yrol == 'surucu' else ''} "
               f"{us(s[f'jt_yetiskin_{yrol}_egim_rrr'])}", transform=b.transAxes, fontsize=6, color=OI["gri"], va="top",
               linespacing=1.1, bbox=zemin)
        b.yaxis.set_major_formatter(FuncFormatter(lambda v_, _: f"{v_:g}"))
    eks[0].set_ylabel("Child casualties per year\n(thousands)")
    fig.legend(handles=[Line2D([], [], color=OI["kirmizi"], marker="o", ms=2.3, lw=1.3, label="Observed"),
                        Line2D([], [], color=OI["siyah"], lw=.9, ls=(0, (3, 1.5)), label="Expected, 2013-2019 trend"),
                        Line2D([], [], color=OI["gri"], lw=.9, ls=(0, (1, 1.2)), label="Expected, 2013-2019 level (no trend)"),
                        mpl.patches.Patch(color=OI["kirmizi"], alpha=.16, lw=0, label="Excess")],
               loc="upper right", bbox_to_anchor=(.99, 1.0), ncol=4, frameon=False, fontsize=6.3)
    kaydet(fig, "efigure_2")


ROLLER = [("s1617", "Riders 16-17 y", OI["yesil"]), ("yolcu", "Passengers", OI["siyah"]),
          ("yaya", "Pedestrians", OI["turuncu"]), ("s16alti", "Riders <16 y", OI["mor"])]
ISARET = dict(s1617="o", yolcu="s", yaya="^", s16alti="D")     # distinct in grayscale


def bant(ax, yazi=False):
    """Shaded bands for the periods compared."""
    for a, b in [(2014.5, 2019.5), (2022.5, 2025.5)]:
        ax.axvspan(a, b, color="#EFEFEF", lw=0, zorder=0)
        if yazi:
            ax.text((a + b) / 2, 1.015, f"{a + .5:.0f}-{b - .5:.0f}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=ETIKET_PT, color=OI["gri"])
    ax.spines[["top", "right"]].set_visible(False)


def harf(fig, x, y, h):
    """Panel letter."""
    fig.text(x, y, h, fontsize=9, fontweight="bold", va="top")


def figure_1():
    """Casualties per 100,000 children (A) by age group, motorcycle-involved and other crashes, and (B) by role."""
    o, rh = T("jp_oran"), T("jk_rol_hiz").set_index("yil")
    fig = plt.figure(figsize=(170 * MM, 100 * MM))
    sol = fig.add_gridspec(2, 2, left=.075, right=.555, bottom=.115, top=.865, hspace=.32, wspace=.16)
    ilk = None
    for i, (g, ad) in enumerate([("15-17", "15-17 y"), ("10-14", "10-14 y"), ("5-9", "5-9 y"), ("0-4", "1-4 y")]):
        ax = fig.add_subplot(sol[i // 2, i % 2], sharex=ilk, sharey=ilk); ilk = ilk or ax
        z = o[o.yas_grubu == g].set_index("yil")
        bant(ax, i < 2)
        ax.plot(z.index, z.diger_100k, color=OI["gri"], lw=1.2, ls=(0, (3, 1.5)))
        ax.plot(z.index, z.moto_100k, "o-", color=OI["mavi"], ms=2.4, lw=1.4)
        for s, r in [("moto_100k", OI["mavi"]), ("diger_100k", OI["gri"])]:
            ax.text(2025.7, z[s].loc[2025], f"{z[s].loc[2025]:.0f}", color=r, fontsize=ETIKET_PT, va="center", fontweight="bold")
        ax.set_title(ad, fontsize=7.5, fontweight="bold", loc="left", pad=11 if i < 2 else 3)
        ax.set_ylim(0, 500); ax.set_xlim(2012.5, 2025.5); ax.set_xticks([2013, 2017, 2021, 2025])
        ax.tick_params(labelbottom=i > 1, labelleft=i % 2 == 0)
        if i > 1: ax.set_xlabel("Year")
    fig.text(.008, .5, "Casualties per 100,000 children in the age group", rotation=90, va="center", fontsize=plt.rcParams["axes.labelsize"])
    fig.legend(handles=[Line2D([], [], color=OI["mavi"], marker="o", ms=2.4, lw=1.4, label="Motorcycle-involved crashes"),
                        Line2D([], [], color=OI["gri"], lw=1.2, ls=(0, (3, 1.5)), label="Other crashes")],
               loc="upper left", bbox_to_anchor=(.065, 1.0), ncol=2, frameon=False)
    c = fig.add_axes([.665, .115, .2, .75]); bant(c, True)
    for rg, ad, r in ROLLER:
        c.plot(rh.index, rh[rg], ISARET[rg] + "-", color=r, ms=3, lw=1.3)
        c.text(2025.8, rh[rg].loc[2025], ad, color=r, fontsize=ETIKET_PT, va="center", fontweight="bold")
    c.set_ylim(0, 60); c.set_xlim(2012.5, 2025.5); c.set_xticks([2013, 2017, 2021, 2025]); c.set_xlabel("Year")
    c.set_ylabel("Casualties in motorcycle-involved crashes\nper 100,000 children aged 1-17 y", linespacing=1.3)
    harf(fig, .008, .985, "A"); harf(fig, .59, .985, "B")
    kaydet(fig, "figure_1", sabit_mm=170.5)


def figure_2():
    """(A) Child deaths by role and year; (B) injured or killed riders aged 16-17 years by license status and year."""
    v = T("jf_cocuk_yas_yil"); v = v[v.yil >= 2015].groupby(["yil", "rg"]).olu.sum().unstack(fill_value=0)
    e = T("jt_ehliyet").set_index("yil").loc[2015:]
    e = pd.DataFrame({k: e[f"y16_{k}"] + e[f"y17_{k}"] for k in ("var", "yok")})
    fig, (a, c) = plt.subplots(1, 2, figsize=(170 * MM, 74 * MM))
    fig.subplots_adjust(left=.075, right=.875, bottom=.14, top=.9, wspace=.75)
    for rg, ad, r in ROLLER:
        a.plot(v.index, v[rg], "-", color=r, lw=.9, alpha=.8); a.plot(v.index, v[rg], ISARET[rg], color=r, ms=3.4)
        a.text(2025.8, v[rg].loc[2025], ad, color=r, fontsize=ETIKET_PT, va="center", fontweight="bold")
    a.set_ylim(0, 90); a.set_ylabel("Child deaths per year,\nmotorcycle-involved crashes", linespacing=1.3)
    c.plot(e.index, e["var"], "o-", color=OI["yesil"], ms=3.2, lw=1.4)
    c.plot(e.index, e["yok"], "o--", color=OI["yesil"], ms=3.2, lw=1.4, mfc="white")
    for s, ad in [("var", "Licensed"), ("yok", "No license")]:
        c.text(2025.8, e[s].loc[2025], ad, color=OI["yesil"], fontsize=ETIKET_PT, va="center", fontweight="bold")
    c.set_ylim(0, 9000); c.yaxis.set_major_formatter(lambda y, _: f"{y:,.0f}")
    c.set_ylabel("Casualties per year,\nmotorcycle riders aged 16-17 y", linespacing=1.3)
    for ax in (a, c):
        bant(ax, True); ax.set_xlim(2014.5, 2025.5); ax.set_xticks(range(2015, 2026, 2)); ax.set_xlabel("Year")
    harf(fig, .008, .985, "A"); harf(fig, .515, .985, "B")
    kaydet(fig, "figure_2", sabit_mm=170.5)


def efigure_5():
    """Odds ratio of being at fault by driver age."""
    ye = T("hj_kusur_toplam"); ye = ye[ye.model.str.startswith("toplam")].drop(columns="model")
    fig, c = plt.subplots(figsize=(GEN * .55, 68 * MM))
    fig.subplots_adjust(left=.2, right=.97, bottom=.22, top=.95)
    sira = ["<16", "16-17", "18-24", "25-34", "35-54", "55-64", "65+"]
    ye = pd.concat([ye, pd.DataFrame([dict(yas="35-54", moto_OR=1, moto_alt=1, moto_ust=1, oto_OR=1, oto_alt=1,
                                           oto_ust=1)])]).set_index("yas").loc[sira]
    x = np.arange(len(sira))
    c.axvspan(-.5, 1.5, color=OI["kirmizi"], alpha=.07, lw=0)
    for k, ad, renk, dx in [("moto", "Motorcycle riders", "kirmizi", -.12), ("oto", "Car drivers", "gri", .12)]:
        c.errorbar(x + dx, ye[f"{k}_OR"], yerr=[ye[f"{k}_OR"] - ye[f"{k}_alt"], ye[f"{k}_ust"] - ye[f"{k}_OR"]],
                   fmt="o", ms=3.2, color=OI[renk], ecolor=OI[renk], elinewidth=1, capsize=1.5, label=ad)
    c.axhline(1, color=OI["gri"], lw=.7, ls=":")
    log_y(c, [.8, 1, 1.5, 2, 3, 5])
    c.set_xticks(x); c.set_xticklabels([g.replace("65+", "≥65") for g in sira], rotation=45, ha="right")
    c.set_xlim(-.5, len(sira) - .5)
    c.set_xlabel("Driver age, y"); c.set_ylabel("Odds ratio of being at fault\n(reference, 35-54 y)")
    c.legend(loc="upper center", fontsize=6.2)
    kaydet(fig, "efigure_5")


def efigure_4():
    """2016 change in the licensing age: event study and share of licensed riders."""
    ev = T("reform_olay")
    fs = T("reform_ilk_asama")
    fig, ax = plt.subplots(1, 2, figsize=(GEN * .75, 62 * MM))
    a = ax[0]
    a.errorbar(ev.yil, ev.irr, yerr=[ev.irr - ev.alt95, ev.ust95 - ev.irr], fmt="o", ms=3.5, color=OI["kirmizi"],
               ecolor=OI["kirmizi"], elinewidth=1, capsize=2)
    a.axhline(1, color=OI["gri"], lw=.7, ls=":"); a.axvline(2015.5, color=OI["siyah"], lw=.8, ls="--")
    a.text(2015.65, .78, "Licensing age\nlowered to 16", fontsize=6.3, va="bottom")
    a.set_ylim(.75, 1.5); a.set_xticks(range(2013, 2020))
    a.set_xticklabels([str(y)[2:] if y != 2013 else "2013" for y in range(2013, 2020)])
    a.set_ylabel("IRR, 16-year-old riders vs controls\n(reference 2015)")
    b = ax[1]
    b.plot(fs.yil, fs.belgeli_pct_16_yas, "o-", ms=2.8, color=OI["kirmizi"], label="Age 16 y")
    b.plot(fs.yil, fs.belgeli_pct_17_yas, "o-", ms=2.8, color=OI["mavi"], label="Age 17 y")
    b.axvline(2015.5, color=OI["siyah"], lw=.8, ls="--")
    b.set_ylim(0, 100); b.set_xticks(range(2013, 2026, 3))
    b.set_ylabel("Crash-involved riders holding\na motorcycle license, %")
    b.legend(loc="upper left", bbox_to_anchor=(.28, 1))
    fig.tight_layout()
    etiket(ax, -0.3, 1.1)
    kaydet(fig, "efigure_4")


def efigure_6():
    """Casualties by hour of the crash, 2023-2025."""
    sa = T("jk_saat").set_index("saat")
    fig, c = plt.subplots(figsize=(GEN * .75, 74 * MM))
    fig.subplots_adjust(left=.12, right=.7, bottom=.17, top=.95)
    for rg, ad, r in ROLLER:
        c.plot(sa.index, sa[rg], ISARET[rg] + "-", color=r, ms=2.6, lw=1.1, label=ad)
    c.plot(sa.index, sa["ref_2554"], color=OI["mavi"], lw=1.4, ls=(0, (3, 1.5)), label="Riders 25-54 y")
    c.set_xticks(range(0, 24, 3)); c.set_xticklabels([f"{h:02d}" for h in range(0, 24, 3)]); c.set_xlim(-.5, 23.5)
    c.set_xlabel("Hour of crash"); c.set_ylabel("Casualties, % of the group, 2023-2025"); c.set_ylim(0, None)
    c.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    kaydet(fig, "efigure_6")


if __name__ == "__main__":
    makale_stili()
    for f in (figure_1, figure_2, efigure_2, efigure_3, efigure_4, efigure_5, efigure_6):
        f()
