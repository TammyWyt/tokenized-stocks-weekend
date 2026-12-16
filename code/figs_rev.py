"""The two body figures.

fig_null.pdf    observed information shares against the calibrated no-leader null, venue by venue, for the
                leading-books system (post-switch weekends) and the perpetual's system (30-minute grid, 24 weekends)
fig_capture.pdf re-based capture of the venues' median move, single stocks without a weekend driver and the three
                crypto-linked stocks, with the following-weekend placebo, by hour
Numbers are read from the macro files the analysis scripts write, so the figures match the text.
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import palette as Pl  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"


def macros(*names):
    d = {}
    for n in names:
        d.update(dict(re.findall(r"\\(?:new|provide)command\{\\(\w+)\}\{([^}]*)\}", (RES / n).read_text())))
    return d


def num(d, k):
    try:
        return float(d[k])
    except (KeyError, ValueError):
        return np.nan


def fig_null(d):
    Pl.setup()
    fig, axes = plt.subplots(1, 2, figsize=(Pl.COL_W, 1.55), sharey=True)
    panels = [
        ("Leading books, post-switch", [("Bybit", "isfixLeadersDarkBybitX", "mcCalMidZero"), ("MEXC Ondo", "isfixLeadersDarkMexcOn", "mcCalMidOne"),
                                        ("Kraken", "isfixLeadersDarkKraken", "mcCalMidTwo"), ("Issuer", "isfixLeadersDarkIssuer", "mcCalMidThree")]),
        ("With the perpetual, 24 wks", [("Perp", "phHlPerp", "phHlPerpNullDet"), ("Bybit", "phBybitX", "phBybitXNullDet"),
                                        ("MEXC Ondo", "phMexcOn", "phMexcOnNullDet"), ("Kraken", "phKraken", "phKrakenNullDet")]),
    ]
    for ax, (title, rows) in zip(axes, panels):
        x = np.arange(len(rows))
        obs = [num(d, o) for _, o, _ in rows]
        lo = [num(d, o + "Lo") for _, o, _ in rows]; hi = [num(d, o + "Hi") for _, o, _ in rows]
        nul = [num(d, n) for _, _, n in rows]
        nlo = [num(d, n + "Lo") for _, _, n in rows]; nhi = [num(d, n + "Hi") for _, _, n in rows]
        ax.bar(x - 0.18, nul, 0.34, color=Pl.GREY, alpha=0.55, label="no-leader null")
        ax.errorbar(x - 0.18, nul, yerr=[np.subtract(nul, nlo), np.subtract(nhi, nul)], fmt="none", ecolor=Pl.GREY, lw=0.7)
        ax.bar(x + 0.18, obs, 0.34, color=Pl.NAVY, label="observed")
        ax.errorbar(x + 0.18, obs, yerr=[np.subtract(obs, lo), np.subtract(hi, obs)], fmt="none", ecolor=Pl.INK, lw=0.7)
        ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], rotation=30, ha="right")
        ax.set_title(title, fontsize=6.5)
    axes[0].set_ylabel("information share")
    axes[0].legend(loc="upper right", fontsize=5.5)
    fig.savefig(RES / "fig_null.pdf")
    plt.close(fig)


def fig_capture(d):
    Pl.setup()
    hours = [("SatTwelve", "Sat 12", 0), ("SunTwelve", "Sun 12", 1), ("SunSeventeen", "Sun 17", 2), ("SunTwenty", "Sun 20", 3),
             ("MonThree", "Mon 3", 4), ("MonNine", "Mon 9", 5)]
    fig, ax = plt.subplots(figsize=(Pl.COL_W, 1.6))
    ax.axvspan(-0.5, 2.5, color=Pl.GREY, alpha=0.22, lw=0)
    ax.axhline(0, color=Pl.GREY, lw=0.6)
    for key, lab, col, off in (("capBMedNine", "single stocks, no weekend driver", Pl.NAVY, -0.12), ("capBMedThree", "COIN, MSTR, CRCL", Pl.AMBER, 0.12),
                               ("capBPlacNine", "placebo: next weekend's gap", Pl.GREY, 0.0)):
        xs, ys, los, his = [], [], [], []
        for h, _, t in hours:
            y = num(d, f"{key}{h}")
            if np.isfinite(y):
                xs.append(t + off); ys.append(y); los.append(num(d, f"{key}{h}Lo")); his.append(num(d, f"{key}{h}Hi"))
        ax.errorbar(xs, ys, yerr=[np.subtract(ys, los), np.subtract(his, ys)], color=col, marker="o", ms=2.5, lw=0.9, capsize=1.5, label=lab)
    ax.set_xticks([t for _, _, t in hours]); ax.set_xticklabels([l for _, l, _ in hours])
    ax.text(-0.45, 0.93, "no reference market open", fontsize=5.5, color=Pl.INK, transform=ax.get_xaxis_transform())
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylabel("share of Monday's gap")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), fontsize=5.5)
    fig.savefig(RES / "fig_capture.pdf")
    plt.close(fig)


if __name__ == "__main__":
    d = macros("ds_numbers.tex", "mc_numbers.tex", "ph_numbers.tex", "capb_numbers.tex")
    fig_null(d)
    fig_capture(d)
    print("written")
