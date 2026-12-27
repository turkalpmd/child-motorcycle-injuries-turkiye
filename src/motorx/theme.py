"""Shared figure style."""
import matplotlib as mpl

MAKALE_RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.labelsize": 7.5, "axes.titlesize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": .3,
    "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.direction": "out", "ytick.direction": "out",
    "lines.linewidth": 1.1, "lines.markersize": 3.5, "errorbar.capsize": 1.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600}
ETIKET_PT = 6.5


def makale_stili():
    """Apply the figure style."""
    mpl.rcParams.update(MAKALE_RC)


def genislik_sabitle(fig, hedef_mm=170.5, tur=6):
    """Adjust the figure width so that the saved (tight) width equals `hedef_mm`."""
    pad = 2 * mpl.rcParams["savefig.pad_inches"]
    for _ in range(tur):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        fark = hedef_mm / 25.4 - (bb.width + pad)
        if abs(fark) < 0.002:
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w + fark, h)
