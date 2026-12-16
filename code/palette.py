"""One palette and one matplotlib style for every figure in the paper.

Roles: NAVY for the primary market and the pool mid, RED for venue sales and the bid (what sellers get),
GREEN for protocols and the ask (what buyers pay), AMBER for peer-to-peer, SKY for relays, GREY for
placebos and reference lines, INK for NAV and text.
"""
import matplotlib as mpl

NAVY = "#1f4e79"
SKY = "#7aa6cf"
GREEN = "#4f9a6e"
AMBER = "#e0a33c"
RED = "#c4483e"
GREY = "#9a9a9a"
INK = "#222222"

COL_W, FULL_W = 3.33, 7.0   # ACM sigconf column and text widths (inches)


def setup() -> None:
    mpl.rcParams.update({
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
