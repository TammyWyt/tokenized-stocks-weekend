"""Numbers derived from the saved panels.

Reads results/vr_panel.csv.gz, is_panel.csv.gz, liq_panel.csv.gz, oracle_panel.csv.gz, oracle_panel_b.csv.gz and, if
present, data/venues15m/hl_funding/*.csv with the 15-minute perpetual bars. Writes results/rev_numbers.tex (macros
prefixed rev, vrNull{Overnight,Premarket}*, and the split macros) and results/tab_split.tex (crypto-linked stocks
against the other nine).

  1. Crypto-linked split: COIN, MSTR and CRCL have a driver that trades all weekend. Dark-window variance ratios,
     the oracle gains and the 2% breach rate by group.
  2. Random-walk null of the Lo-MacKinlay estimator at each segment's path length (184 dark, 32 overnight, 22
     pre-market fifteen-minute returns), with weekend-bootstrap intervals on the dark and overnight medians.
  3. By period: dark-window ratios and xStocks shares before and from September 2026.
  4. Pairwise dominance rates of Hasbrouck bounds and Putnins' information leadership share for the leading pairs.
  5. Haircuts: the weekend gap's 95th and 99th percentiles, and the dollar flow that moves a book's price 1% and 2%.
  6. The perpetual's anchor: hourly premium against its oracle, and whether the oracle moves in the dark window.
"""
import sys
from pathlib import Path

import re
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from discovery_analysis import variance_ratio  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
DATA = Path(__file__).resolve().parent.parent / "data"
CL = {"COIN", "MSTR", "CRCL"}
SPLIT_FROM = "2026-09-01"
HOURS = ["satTwelve", "sunTwelve", "sunSeventeen", "sunNineteen", "sunTwentytwo", "monEight"]
HLAB = {"satTwelve": "Sat 12", "sunTwelve": "Sun 12", "sunSeventeen": "Sun 17", "sunNineteen": "Sun 19", "sunTwentytwo": "Sun 22", "monEight": "Mon 8"}
CAND_SHORT = {"loo_bybit": "Bybit fitted", "half_bybit": "half Bybit", "half_median_books": "half median", "loo_fut_bybit": "futures and Bybit fitted"}
M = {}
rng = np.random.default_rng(0)


def macro(k, v):
    M[k] = v


def f(x, nd=2):
    if x is None or not np.isfinite(x):
        return "--"
    out = f"{x:,.{nd}f}"
    return out[1:] if out.startswith("-") and float(out.replace(",", "")) == 0 else out


def cap(s):
    return "".join(p.capitalize() for p in s.split("_"))


def grp(t):
    return "Three" if t in CL else "Nine"


def boot_median(x, by, reps=1000):
    """Median over token-weekends with a bootstrap over weekends."""
    g = {k: v.values for k, v in x.groupby(by)}
    keys = list(g)
    med = np.nanmedian(x.values)
    draws = [np.nanmedian(np.concatenate([g[keys[i]] for i in rng.integers(0, len(keys), len(keys))])) for _ in range(reps)]
    return med, np.percentile(draws, 2.5), np.percentile(draws, 97.5), len(keys)


def paired(E, hour, cand, group=None):
    """Mean paired difference of a candidate's absolute error against Friday's close, bootstrap over weekends; RMSE too."""
    x = E[E.hour == hour]
    if group is not None:
        x = x[x.ticker.isin(CL) == (group == "Three")]
    fr = x[x.cand == "friday"].set_index(["ticker", "weekend"]).err
    xi = x[x.cand == cand].set_index(["ticker", "weekend"]).err
    both = pd.DataFrame({"c": xi, "f": fr.reindex(xi.index)}).dropna().reset_index()
    if len(both) < 10 or both.weekend.nunique() < 5:
        return None
    both["d"] = both.c - both.f
    g = both.groupby("weekend")[["d"]].mean()
    gs = both.assign(c2=both.c ** 2, f2=both.f ** 2).groupby("weekend")[["c2", "f2"]].mean()
    wk = g.index.values
    dr, rr = [], []
    for _ in range(1000):
        s = rng.choice(wk, len(wk))
        dr.append(g.loc[s].d.mean())
        m = gs.loc[s].mean()
        rr.append(np.sqrt(m.c2) - np.sqrt(m.f2))
    m = gs.mean()
    return dict(diff=g.d.mean(), lo=np.percentile(dr, 2.5), hi=np.percentile(dr, 97.5), rdiff=np.sqrt(m.c2) - np.sqrt(m.f2),
                rlo=np.percentile(rr, 2.5), rhi=np.percentile(rr, 97.5), n=len(both), nw=len(wk), mae_f=both.f.mean(), mae=both.c.mean(),
                rmse_f=np.sqrt(m.f2))


def main():
    VR = pd.read_csv(RES / "vr_panel.csv.gz")
    IS = pd.read_csv(RES / "is_panel.csv.gz")
    LQ = pd.read_csv(RES / "liq_panel.csv.gz")
    E = pd.read_csv(RES / "oracle_panel.csv.gz")
    EB = pd.read_csv(RES / "oracle_panel_b.csv.gz")
    for d in (VR, IS, LQ, E, EB):
        d["grp"] = d.ticker.map(grp)

    # ---- 1. variance ratios by group, dark window and overnight, with weekend-bootstrap intervals on the medians
    for seg, slab in (("dark", "Dark"), ("overnight", "Overnight")):
        x = VR[VR.seg == seg]
        for v in ("bybit_x", "kraken", "mexc_x", "mexc_on", "gate_x", "gate_on", "issuer", "hl_perp", "dex"):
            y = x[x.venue == v]
            if len(y) < 5:
                continue
            med, lo, hi, nw = boot_median(y.vr12, y.weekend)
            macro(f"vr{cap(v)}{slab}TwelveLo", f(lo)); macro(f"vr{cap(v)}{slab}TwelveHi", f(hi)); macro(f"vr{cap(v)}{slab}NW", f"{nw}")
            for g in ("Nine", "Three"):
                z = y[y.grp == g]
                if len(z) >= 5:
                    macro(f"vrS{g}{cap(v)}{slab}Twelve", f(z.vr12.median())); macro(f"vrS{g}{cap(v)}{slab}Three", f(z.vr3.median()))
                    macro(f"vrS{g}{cap(v)}{slab}N", f"{len(z)}")

    # ---- 2. the estimator under a random walk at each segment's path length
    reps = 4000
    for n, slab in ((184, "Dark"), (32, "Overnight"), (22, "Premarket")):
        for k, klab in ((4, "Three"), (12, "Twelve")):
            if n < 2 * k + 4:
                continue
            sims = np.array([variance_ratio(np.cumsum(rng.standard_normal(n + 1)), k) for _ in range(reps)])
            # the medians themselves are in ds_numbers.tex (discovery_analysis.py); here only the 5th and 95th percentiles
            macro(f"vrNull{slab}{klab}Lo", f(np.nanpercentile(sims, 5))); macro(f"vrNull{slab}{klab}Hi", f(np.nanpercentile(sims, 95)))
    # ratio of the measured median to its null (from ds_numbers.tex), dark and overnight, three hours
    import re as _re
    dsn = dict(_re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", (RES / "ds_numbers.tex").read_text()))
    for v in ("bybit_x", "kraken", "mexc_x", "mexc_on", "issuer", "hl_perp", "dex"):
        for seg, slab in (("dark", "Dark"), ("overnight", "Overnight")):
            y = VR[(VR.seg == seg) & (VR.venue == v)]
            if len(y) >= 5:
                macro(f"vrRel{cap(v)}{slab}Twelve", f(y.vr12.median() / float(dsn[f"vrNull{slab}Twelve"])))

    # ---- 3. by period: dark-window ratios and xStocks shares before and from September 2026
    d = VR[VR.seg == "dark"]
    for v in ("bybit_x", "kraken", "mexc_on", "mexc_x", "issuer"):
        for lab, m in (("Early", d.weekend < SPLIT_FROM), ("Late", d.weekend >= SPLIT_FROM)):
            y = d[(d.venue == v) & m]
            if len(y) >= 5:
                macro(f"vrP{lab}{cap(v)}Twelve", f(y.vr12.median())); macro(f"vrP{lab}{cap(v)}N", f"{len(y)}"); macro(f"vrP{lab}{cap(v)}NW", f"{y.weekend.nunique()}")
    s = IS[IS.seg == "dark"]
    for v in ("bybit_x", "mexc_x", "mexc_on", "kraken", "hl_perp"):
        for lab, m in (("Early", s.weekend < SPLIT_FROM), ("Late", s.weekend >= SPLIT_FROM)):
            y = s[(s.venue == v) & m]
            if len(y) >= 5:
                macro(f"isP{lab}{cap(v)}", f(y.is_mid.mean())); macro(f"isP{lab}{cap(v)}N", f"{len(y)}")
    macro("revSplitMonth", "September 2026")

    # ---- 4. dominance rates of the Hasbrouck bounds and Putnins' ILS, dark window, within the same estimated system
    pairs = [("bybit_x", "mexc_x"), ("bybit_x", "kraken"), ("mexc_x", "kraken"), ("mexc_on", "bybit_x"), ("hl_perp", "mexc_on"), ("hl_perp", "bybit_x"), ("mexc_on", "issuer")]
    sysid = ["ticker", "weekend", "seg", "nven"]
    for a, b in pairs:
        A = s[s.venue == a].set_index(sysid); B = s[s.venue == b].set_index(sysid)
        J = A.join(B, lsuffix="_a", rsuffix="_b", how="inner")
        if len(J) < 5:
            continue
        key = f"dom{cap(a)}{cap(b)}"
        macro(key + "A", f(100 * (J.is_lo_a > J.is_hi_b).mean(), 0)); macro(key + "B", f(100 * (J.is_lo_b > J.is_hi_a).mean(), 0))
        macro(key + "N", f"{len(J)}")
        # Putnins (2013): ILS_a = |IS_a/IS_b * CS_b/CS_a|, normalized with ILS_b; mean over systems
        with np.errstate(divide="ignore", invalid="ignore"):
            la = np.abs(J.is_mid_a / J.is_mid_b * J.gg_b / J.gg_a); lb = np.abs(J.is_mid_b / J.is_mid_a * J.gg_a / J.gg_b)
            ils = (la / (la + lb)).replace([np.inf, -np.inf], np.nan).dropna()
        macro(key + "Ils", f(ils.mean())); macro(key + "IlsMed", f(ils.median())); macro(key + "IsA", f(J.is_mid_a.mean())); macro(key + "IsB", f(J.is_mid_b.mean()))

    # ---- 4b. H1's first half: within the same estimated system (token-weekend, full dark-window systems), regress a
    # venue's information share on how often it posts and on its measured transitory noise (one minus its one-hour
    # variance ratio), with a bootstrap over weekends
    d = IS[IS.seg == "dark"][["ticker", "weekend", "venue", "is_mid", "upd"]]
    v = VR[VR.seg == "dark"][["ticker", "weekend", "venue", "vr3"]]
    h1 = d.merge(v, on=["ticker", "weekend", "venue"])
    h1["noise"] = (1 - h1.vr3).clip(lower=0)
    h1["sys"] = h1.ticker + h1.weekend
    for c in ("is_mid", "upd", "noise"):
        h1[c + "_w"] = h1[c] - h1.groupby("sys")[c].transform("mean")
    def h1fit(z):
        return np.linalg.lstsq(np.c_[z.upd_w, z.noise_w], z.is_mid_w, rcond=None)[0]
    b = h1fit(h1)
    gw = {w: h1[h1.weekend == w] for w in h1.weekend.unique()}
    keys = list(gw)
    Bs = np.array([h1fit(pd.concat([gw[keys[i]] for i in rng.integers(0, len(keys), len(keys))])) for _ in range(1000)])
    macro("hOneUpd", f(b[0])); macro("hOneUpdLo", f(np.percentile(Bs[:, 0], 2.5))); macro("hOneUpdHi", f(np.percentile(Bs[:, 0], 97.5)))
    macro("hOneNoise", f(b[1])); macro("hOneNoiseLo", f(np.percentile(Bs[:, 1], 2.5))); macro("hOneNoiseHi", f(np.percentile(Bs[:, 1], 97.5)))
    macro("hOneN", f"{len(h1):,}"); macro("hOneSys", f"{h1.sys.nunique()}")
    # noise measured out of sample: the same venue's one-hour ratio on the same token's previous weekend, so that the
    # share and the noise do not come from the same path
    pv_ = VR[VR.seg == "dark"][["ticker", "weekend", "venue", "vr3"]].sort_values("weekend")
    pv_["vr3_prev"] = pv_.groupby(["ticker", "venue"]).vr3.shift(1)
    h1o = h1.merge(pv_[["ticker", "weekend", "venue", "vr3_prev"]], on=["ticker", "weekend", "venue"]).dropna(subset=["vr3_prev"])
    h1o["noise_o"] = (1 - h1o.vr3_prev).clip(lower=0)
    h1o = h1o[h1o.groupby("sys").venue.transform("size") >= 2]
    for c in ("is_mid", "upd", "noise_o"):
        h1o[c + "_w"] = h1o[c] - h1o.groupby("sys")[c].transform("mean")
    def h1fo(z):
        return np.linalg.lstsq(np.c_[z.upd_w, z.noise_o_w], z.is_mid_w, rcond=None)[0]
    bo = h1fo(h1o)
    gw = {w: h1o[h1o.weekend == w] for w in h1o.weekend.unique()}; keys = list(gw)
    Bo = np.array([h1fo(pd.concat([gw[keys[i]] for i in rng.integers(0, len(keys), len(keys))])) for _ in range(1000)])
    macro("hOneOutNoise", f(bo[1])); macro("hOneOutNoiseLo", f(np.percentile(Bo[:, 1], 2.5))); macro("hOneOutNoiseHi", f(np.percentile(Bo[:, 1], 97.5)))
    macro("hOneOutUpd", f(bo[0])); macro("hOneOutN", f"{len(h1o):,}")

    # the proposition's own form: R_k proportional to l^2 / (1 + 2 l q), q the noise-to-signal ratio noise/vr3,
    # normalized within the system; correlation with the estimated share within systems
    q = h1.noise / h1.vr3.clip(lower=0.05)
    r = h1.upd ** 2 / (1 + 2 * h1.upd * q)
    h1["pred"] = r / r.groupby(h1.sys).transform("sum")
    h1["pred_w"] = h1.pred - h1.groupby("sys").pred.transform("mean")
    macro("hOnePredCorr", f(np.corrcoef(h1.pred_w, h1.is_mid_w)[0, 1]))
    macro("hOneUpdOnlyCorr", f(np.corrcoef(h1.upd_w, h1.is_mid_w)[0, 1]))

    # ---- 4c. the perpetual or time: dark-window three-hour variance ratios of the books and the issuer on tokens the
    # perpetual lists against SPY and QQQ, which it does not, before and from September 2026; venue-by-weekend and
    # venue-by-token effects, bootstrap over weekends
    PERP = {"AAPL", "AMZN", "GOOGL", "META", "MSFT", "NVDA", "TSLA"}       # listed by the perpetual, crypto-linked excluded
    x0 = VR[(VR.seg == "dark")]
    x0 = x0[~x0.ticker.isin(CL)]
    x = x0[x0.venue.isin(["kraken", "mexc_on", "mexc_x", "issuer"])].dropna(subset=["vr12"]).copy()
    x["tr"] = x.ticker.isin(PERP); x["late"] = x.weekend >= SPLIT_FROM
    x["i"] = (x.tr & x.late).astype(float)
    def twfe(z):
        # exact two-way fixed effects on an unbalanced panel: alternate demeaning by venue-weekend and venue-token
        z = z.copy()
        z["a"] = z.venue + "|" + z.weekend.astype(str); z["b"] = z.venue + "|" + z.ticker
        out = {}
        for c in ("vr12", "i"):
            y = z[c].astype(float).values.copy()
            for _ in range(200):
                y0 = y.copy()
                y = y - pd.Series(y).groupby(z.a.values).transform("mean").values
                y = y - pd.Series(y).groupby(z.b.values).transform("mean").values
                if np.max(np.abs(y - y0)) < 1e-10:
                    break
            out[c] = y
        den = (out["i"] ** 2).sum()
        return (out["i"] * out["vr12"]).sum() / den if den > 0 else np.nan
    gw = {w: x[x.weekend == w] for w in x.weekend.unique()}
    keys = list(gw)
    Bs = np.array([twfe(pd.concat([gw[keys[i]] for i in rng.integers(0, len(keys), len(keys))])) for _ in range(1000)])
    macro("perpDid", f(twfe(x))); macro("perpDidLo", f(np.nanpercentile(Bs, 2.5))); macro("perpDidHi", f(np.nanpercentile(Bs, 97.5)))
    k = x[x.venue == "kraken"]
    for tl, tv in (("Listed", True), ("Unlisted", False)):
        for pl, pv in (("Early", False), ("Late", True)):
            macro(f"perpKr{tl}{pl}", f(k[(k.tr == tv) & (k.late == pv)].vr12.median()))
    macro("perpDidControlN", f"{int((~x.tr & x.late).sum())}")

    # ---- 5. oracle gains by group, from Friday's close and from Friday 20:00
    for base, EE in (("", E), ("B", EB)):
        for h in HOURS:
            for c in ("half_bybit", "loo_bybit", "bybit_x", "futures", "loo_fut_bybit", "half_median_books", "median_books"):
                for g in ("Nine", "Three", None):
                    r = paired(EE, h, c, g)
                    if r is None:
                        continue
                    key = f"orcS{base}{g or 'All'}{cap(c)}{h[0].upper() + h[1:]}"
                    macro(key, f(r["diff"], 0)); macro(key + "Lo", f(r["lo"], 0)); macro(key + "Hi", f(r["hi"], 0))
                    macro(key + "R", f(r["rdiff"], 0)); macro(key + "RLo", f(r["rlo"], 0)); macro(key + "RHi", f(r["rhi"], 0))
                    macro(key + "N", f"{r['n']}"); macro(key + "NW", f"{r['nw']}"); macro(key + "MaeF", f(r["mae_f"], 0)); macro(key + "RmseF", f(r["rmse_f"], 0))
                    macro(key + "Pct", f(100 * r["diff"] / r["mae_f"], 1))
    # Diebold-Mariano tests of each mark against Friday's close on weekend-mean loss differentials, with the
    # Harvey-Leybourne-Newbold small-sample correction (h = 1), and a Holm step-down across hours and candidates
    from scipy import stats
    tests = []
    for base, EE in (("", E), ("B", EB), ("Nine", E[~E.ticker.isin(CL)]), ("BNine", EB[~EB.ticker.isin(CL)])):
        for h in HOURS:
            for c in ("loo_bybit", "half_bybit", "half_median_books", "loo_fut_bybit"):
                x = EE[EE.hour == h]
                fr = x[x.cand == "friday"].set_index(["ticker", "weekend"]).err
                xi = x[x.cand == c].set_index(["ticker", "weekend"]).err
                both = pd.DataFrame({"c": xi, "f": fr.reindex(xi.index)}).dropna().reset_index()
                if len(both) < 10 or both.weekend.nunique() < 8:
                    continue
                for loss, llab in (("abs", "A"), ("sq", "S")):
                    d = (both.c - both.f) if loss == "abs" else (both.c ** 2 - both.f ** 2)
                    dw = d.groupby(both.weekend).mean()
                    W = len(dw)
                    t = dw.mean() / np.sqrt(dw.var(ddof=1) / W) * np.sqrt((W - 1) / W)
                    pv = 2 * stats.t.sf(abs(t), W - 1)
                    key = f"dm{base}{cap(c)}{h[0].upper() + h[1:]}{llab}"
                    macro(key + "T", f(t, 1)); macro(key + "P", f(pv, 3)); macro(key + "W", f"{W}")
                    tests.append(dict(base=base, hour=h, cand=c, loss=llab, p=pv, t=t))
    Tst = pd.DataFrame(tests)
    for base in ("", "B", "Nine", "BNine"):
        for llab in ("A", "S"):
            x = Tst[(Tst.base == base) & (Tst.loss == llab)].sort_values("p").reset_index(drop=True)
            m = len(x)
            holm = [(x.p[i] <= 0.05 / (m - i)) for i in range(m)]
            # step-down: once a hypothesis fails, all later ones fail
            k = 0
            while k < m and holm[k]:
                k += 1
            macro(f"dm{base}Holm{llab}N", f"{k}"); macro(f"dm{base}Holm{llab}M", f"{m}")
            macro(f"dm{base}Holm{llab}Min", f(x.p.min(), 3) if m else "--")
            macro(f"dm{base}Bonf{llab}N", f"{int((x.p <= 0.05 / m).sum())}" if m else "0")
            if k:
                macro(f"dm{base}Holm{llab}Which", "; ".join(f"{CAND_SHORT.get(r.cand, r.cand)} at {HLAB[r.hour]}" for _, r in x.iloc[:k].iterrows()))

    # the breach of a 2% haircut and the haircuts that give 5% and 1% breach rates: the weekend gap itself
    for g in ("Nine", "Three", None):
        x = E[(E.cand == "friday") & (E.hour == "satTwelve")]
        if g:
            x = x[x.grp == g]
        gl = g or "All"
        macro(f"orcS{gl}FridayBig", f(100 * x.big.mean(), 0)); macro(f"orcS{gl}GapMed", f(x.err.median(), 0))
        if "over" in x:
            macro(f"orcS{gl}FridayDown", f(100 * (x.over > 200).mean(), 0))   # one-sided: the open more than 2% below the mark
        macro(f"orcS{gl}HairNinetyFive", f(x.err.quantile(0.95) / 100, 1)); macro(f"orcS{gl}HairNinetyNine", f(x.err.quantile(0.99) / 100, 1))
        macro(f"orcS{gl}N", f"{len(x)}")
        # the haircut that would be needed at Monday 08:00 marking at Bybit's price
        y = E[(E.cand == "bybit_x") & (E.hour == "monEight")]
        if g:
            y = y[y.grp == g]
        if len(y):
            macro(f"orcS{gl}HairNinetyFiveMon", f(y.err.quantile(0.95) / 100, 1))

    # ---- 5b. a lender's loss: collateral marked at m with haircut h is under-collateralized when the open is below
    # m(1-h); the loss per dollar lent is max(0, over - h) in log terms, averaged over token-weekends (expected loss) and
    # over the worst 5% (expected shortfall), by mark, hour and group
    if "over" in E:
        for base, EE in (("", E), ("B", EB)):
            for h in ("sunSeventeen", "sunTwentytwo", "monEight"):
                for c in ("friday", "half_bybit", "half_median_books", "bybit_x"):
                    for g in ("Nine", "Three"):
                        x = EE[(EE.hour == h) & (EE.cand == c) & (EE.ticker.isin(CL) == (g == "Three"))]
                        if len(x) < 20:
                            continue
                        for hc, hlab in ((200, "Two"), (500, "Five")):
                            loss = np.maximum(0.0, x.over.values - hc)          # bp per dollar lent
                            key = f"lossS{base}{g}{cap(c)}{h[0].upper() + h[1:]}{hlab}"
                            macro(key + "EL", f(loss.mean(), 1)); macro(key + "ES", f(np.sort(loss)[-max(1, len(loss) // 20):].mean(), 0))
                            macro(key + "N", f"{len(x)}")
                        # the haircut at which the expected loss falls below one basis point per dollar lent
                        hs = np.arange(0, 1500, 10)
                        el = [np.maximum(0.0, x.over.values - hc_).mean() for hc_ in hs]
                        ok = [hc_ for hc_, e_ in zip(hs, el) if e_ < 1.0]
                        macro(f"lossS{base}{g}{cap(c)}{h[0].upper() + h[1:]}HairOneBp", f((ok[0] if ok else np.nan) / 100, 1))

    # ---- 5c. the same on paired samples: each mark against Friday's close on exactly the token-weekends the mark exists
    if "over" in E:
        for base, EE in (("", E), ("B", EB)):
            for h in ("sunSeventeen", "sunTwentytwo", "monEight"):
                x = EE[EE.hour == h]
                fr = x[x.cand == "friday"].set_index(["ticker", "weekend"]).over
                for c in ("half_median_books", "half_bybit", "bybit_x", "median_books"):
                    xi = x[x.cand == c].set_index(["ticker", "weekend"]).over
                    both = pd.DataFrame({"m": xi, "f": fr.reindex(xi.index)}).dropna().reset_index()
                    for g in ("Nine", "Three"):
                        z = both[both.ticker.isin(CL) == (g == "Three")]
                        if len(z) < 20:
                            continue
                        key = f"lossP{base}{g}{cap(c)}{h[0].upper() + h[1:]}"
                        hs = np.arange(0, 1500, 10)
                        for col, lab in (("m", "Mark"), ("f", "Close")):
                            macro(key + lab + "EL", f(np.maximum(0, z[col].values - 200).mean(), 1))
                            el = [np.maximum(0, z[col].values - hc).mean() for hc in hs]
                            ok = [hc for hc, e_ in zip(hs, el) if e_ < 1.0]
                            macro(key + lab + "Hair", f((ok[0] if ok else np.nan) / 100, 1))
                        macro(key + "N", f"{len(z)}"); macro(key + "Tk", f"{z.ticker.nunique()}")
                        # weekend-bootstrap interval for the haircut on the close and on the mark
                        def hair(vals):
                            el = [np.maximum(0, vals - hc).mean() for hc in hs]
                            ok = [hc for hc, e_ in zip(hs, el) if e_ < 1.0]
                            return (ok[0] if ok else np.nan) / 100
                        gwk = {w: z[z.weekend == w] for w in z.weekend.unique()}; kk = list(gwk)
                        for col, lab in (("m", "Mark"), ("f", "Close")):
                            bs = [hair(pd.concat([gwk[kk[i]] for i in rng.integers(0, len(kk), len(kk))])[col].values) for _ in range(300)]
                            macro(key + lab + "HairLo", f(np.nanpercentile(bs, 2.5), 1)); macro(key + lab + "HairHi", f(np.nanpercentile(bs, 97.5), 1))

    # ---- 6. the flow that moves a book: median dark-window impact (bp per $10,000) -> dollars for 1% and 2%
    d = LQ[LQ.seg == "dark"]
    imp = d.groupby("venue").impact.median()
    for v in ("bybit_x", "mexc_on", "mexc_x", "kraken", "hl_perp"):
        if v in imp and imp[v] > 0:
            macro(f"flowOne{cap(v)}", f(100 / imp[v] * 1e4 / 1e3, 0)); macro(f"flowTwo{cap(v)}", f(200 / imp[v] * 1e4 / 1e3, 0))
    # moving the median of four books 2% means moving the three cheapest; the half-weight marks need twice the move
    books = sorted(200 / imp[v] * 1e4 for v in ("bybit_x", "mexc_on", "mexc_x", "kraken") if v in imp and imp[v] > 0)
    macro("flowTwoBooks", f(sum(books[:3]) / 1e3, 0)); macro("flowTwoHalfBooks", f(2 * sum(books[:3]) / 1e3, 0))
    macro("flowTwoHalfBybit", f(2 * 200 / imp["bybit_x"] * 1e4 / 1e3, 0))

    # ---- 7. the perpetual's anchor: premium against the oracle, and the oracle's own movement, by segment
    fdir = DATA / "venues15m" / "hl_funding"
    if fdir.exists() and any(fdir.glob("*.csv")):
        rows = []
        for p in sorted(fdir.glob("*.csv")):
            tk = p.stem
            fh = pd.read_csv(p)
            bars = pd.read_csv(DATA / "venues15m" / "hl_perp" / f"{tk}.csv")
            bars["t"] = pd.to_datetime(bars.t, unit="s", utc=True)
            px = bars.set_index("t").close
            fh["t"] = pd.to_datetime(fh.t, unit="s", utc=True).dt.floor("h")
            fh = fh.drop_duplicates("t").set_index("t").sort_index()
            # the perpetual's price at the funding hour: the bar closing at or just before it
            fh["p"] = px.reindex(fh.index, method="ffill")
            fh["oracle"] = fh.p / (1 + fh.premium)
            ny = fh.index.tz_convert("America/New_York")
            dow, hr = ny.dayofweek, ny.hour + ny.minute / 60
            dark = ((dow == 4) & (hr >= 20)) | (dow == 5) | ((dow == 6) & (hr < 18))
            regular = (dow <= 4) & (hr >= 9.5) & (hr < 16)
            fh["seg"] = np.where(dark, "dark", np.where(regular, "regular", "other"))
            fh["dlo"] = np.log(fh.oracle).diff() * 1e4
            fh["dlp"] = np.log(fh.p).diff() * 1e4
            fh["ticker"] = tk
            rows.append(fh.reset_index())
        F = pd.concat(rows)
        for seg, slab in (("dark", "Dark"), ("regular", "Regular")):
            x = F[F.seg == seg].dropna(subset=["p"])
            macro(f"hlPrem{slab}Med", f(1e4 * x.premium.abs().median(), 1)); macro(f"hlPrem{slab}Ninety", f(1e4 * x.premium.abs().quantile(0.9), 1))
            macro(f"hlOracleMove{slab}", f(x.dlo.abs().median(), 1)); macro(f"hlPerpMove{slab}", f(x.dlp.abs().median(), 1))
            macro(f"hlOracleFlat{slab}", f(100 * (x.dlo.abs() < 1).mean(), 0))
            macro(f"hlFund{slab}", f(1e4 * x.fundingRate.abs().median(), 2)); macro(f"hlN{slab}", f"{len(x)}")
        # within a dark window, how far the oracle drifts from Friday 20:00: median absolute log change across the window
        F = F.reset_index(drop=True)
        F["wk"] = F.t.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.to_period("W-SUN").astype(str)
        drift = []
        for (tk, wk), x in F[F.seg == "dark"].groupby(["ticker", "wk"]):
            x = x.sort_values("t")
            if len(x) > 20:
                drift.append(1e4 * abs(np.log(x.oracle.iloc[-1] / x.oracle.iloc[0])))
        macro("hlOracleDriftDark", f(np.median(drift), 0)); macro("hlOracleDriftN", f"{len(drift)}")
        F.to_csv(RES / "hl_oracle.csv.gz", index=False)
        # what does the deployer's oracle read? hourly log changes of the backed-out oracle on the contemporaneous and
        # lagged hourly changes of the three bar books (Bybit xStocks, MEXC Ondo, MEXC xStocks), dark window and regular hours
        rows = []
        for tk in F.ticker.unique():
            o = F[F.ticker == tk].set_index("t").oracle.dropna()
            X = {}
            for v in ("bybit_x", "mexc_on", "mexc_x"):
                pth = DATA / "venues5m" / v / f"{tk}.csv"
                if not pth.exists():
                    continue
                b = pd.read_csv(pth); b = b[b.qv > 0]
                px = pd.Series(b.close.values, index=pd.to_datetime(b.t, unit="s", utc=True)).sort_index()
                X[v] = np.log(px.reindex(o.index, method="ffill"))
            if len(X) < 2:
                continue
            d = pd.DataFrame(X).diff()
            d["o"] = np.log(o).diff()
            # lags within the token and over contiguous hours only
            contiguous = pd.Series(d.index, index=d.index).diff() == pd.Timedelta("1h")
            for c_ in list(X) + ["o"]:
                d[c_ + "_lag"] = d[c_].shift(1).where(contiguous)
            d["seg"] = F[F.ticker == tk].set_index("t").seg.reindex(d.index)
            rows.append(d.dropna(subset=["o"] + list(X)))
        G = pd.concat(rows).reset_index(drop=True)   # timestamps repeat across tickers; align on a fresh index
        for seg, slab in (("dark", "Dark"), ("regular", "Regular")):
            g = G[G.seg == seg]
            Xm = g[[c for c in ("bybit_x", "mexc_on", "mexc_x") if c in g]]
            Xl = g[[c + "_lag" for c in Xm.columns]]
            Z = pd.concat([Xm, Xl], axis=1).dropna(); y = g.o.loc[Z.index]
            if len(Z) < 50:
                continue
            A = np.c_[np.ones(len(Z)), Z.values]
            beta, *_ = np.linalg.lstsq(A, y.values, rcond=None)
            r2 = 1 - np.sum((y.values - A @ beta) ** 2) / np.sum((y.values - y.mean()) ** 2)
            A0 = np.c_[np.ones(len(Z)), Xm.loc[Z.index].values]
            b0, *_ = np.linalg.lstsq(A0, y.values, rcond=None)
            r20 = 1 - np.sum((y.values - A0 @ b0) ** 2) / np.sum((y.values - y.mean()) ** 2)
            macro(f"hlOracleR{slab}", f(r2)); macro(f"hlOracleRContemp{slab}", f(r20)); macro(f"hlOracleRegN{slab}", f"{len(Z)}")
            macro(f"hlOracleBetaSum{slab}", f(float(np.sum(b0[1:]))))
            for j, c in enumerate(Xm.columns):
                macro(f"hlOracleBeta{cap(c)}{slab}", f(b0[1 + j]))
            # and the reverse: do the books' changes load on the oracle's lagged change?
            yb = Xm.loc[Z.index].mean(axis=1).values
            Ar = np.c_[np.ones(len(Z)), g.o_lag.loc[Z.index].values]
            br, *_ = np.linalg.lstsq(Ar, yb, rcond=None)
            macro(f"hlBooksOnLagOracle{slab}", f(br[1]))

    # ---- relative-magnitude breakdown for the tokenization DiD (Rambachan and Roth 2023, simplified): the stacked
    # post-listing estimate stays distinguishable from zero while post-period violations of parallel trends are at
    # most M times the largest pre-period event-time coefficient
    import re
    td = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", (RES / "td_numbers.tex").read_text()))
    for lab, est, se, pre in (("GapAbs", "tdGapAbsStk", "tdGapAbsStkSE", "tdGapAbsPreMaxAbs"), ("OvernightShare", "tdOvernightShareStk", "tdOvernightShareStkSE", "tdOvernightSharePreMaxAbs")):
        b, s_, m_ = float(td[est]), float(td[se]), float(td[pre])
        macro(f"td{lab}BreakM", f(max(0.0, abs(b) - 1.96 * s_) / m_, 1) if m_ > 0 else "--")

    # ---- table: the crypto-linked three against the other nine
    L = [r"\begin{table}[tbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
         r"\caption{The three crypto-linked stocks (COIN, MSTR, CRCL), whose main driver trades through the weekend, against the tokens without one. Variance ratios of 15-minute returns at three hours, medians over token-weekends; capture rows are re-based at Friday 20:00 for the seven single stocks without a weekend driver and the three with one; Bybit rows cover the five ordinary and two crypto-linked stocks Bybit lists; oracle rows are the change against Friday's close in bp, in mean absolute error from the close and in root mean squared error re-based at Friday 20:00, with bootstrap intervals over weekends; the haircut is the one at which a lender's expected loss per dollar lent falls below a basis point.}",
         r"\label{tab:split}", r"\begin{tabular}{lrr}", r"\toprule", r" & No weekend driver & COIN, MSTR, CRCL \\", r"\midrule",
         r"\multicolumn{3}{l}{\emph{Dark-window variance ratio, three hours}} \\"]
    for v, lab in (("bybit_x", "Bybit xStocks"), ("kraken", "Kraken xStocks"), ("mexc_on", "MEXC Ondo"), ("issuer", "Issuer quote"), ("hl_perp", "Hyperliquid perp")):
        a, b = M.get(f"vrSNine{cap(v)}DarkTwelve", "--"), M.get(f"vrSThree{cap(v)}DarkTwelve", "--")
        L.append(f"{lab} & {a} ({M.get(f'vrSNine{cap(v)}DarkN', '')}) & {b} ({M.get(f'vrSThree{cap(v)}DarkN', '')}) \\\\")
    L.append(r"\multicolumn{3}{l}{\emph{Half of Bybit's move, MAE change, bp}} \\")
    for h in ("satTwelve", "sunTwentytwo"):
        cells = []
        for g in ("Nine", "Three"):
            k = f"orcS{g}HalfBybit{h[0].upper() + h[1:]}"
            cells.append(f"{M[k]} [{M[k + 'Lo']}, {M[k + 'Hi']}]" if k in M else "--")
        L.append(f"{HLAB[h]} & " + " & ".join(cells) + r" \\")
    L.append(r"\multicolumn{3}{l}{\emph{Bybit fitted, re-based, RMSE change, bp}} \\")
    for h in ("satTwelve", "sunTwelve", "sunSeventeen", "sunNineteen"):
        cells = []
        for g in ("Nine", "Three"):
            k = f"orcSB{g}LooBybit{h[0].upper() + h[1:]}"
            cells.append(f"{M[k + 'R']} [{M[k + 'RLo']}, {M[k + 'RHi']}]" if k + "R" in M else "--")
        L.append(f"{HLAB[h]} & " + " & ".join(cells) + r" \\")
    cb = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", (RES / "capb_numbers.tex").read_text()))
    L.append(r"\multicolumn{3}{l}{\emph{Re-based capture, venues' median move}} \\")
    for h, hl in (("SatTwelve", "Sat 12"), ("SunSeventeen", "Sun 17"), ("SunTwenty", "Sun 20")):
        cells = [f"{cb[f'capBMed{g}{h}']} [{cb[f'capBMed{g}{h}Lo']}, {cb[f'capBMed{g}{h}Hi']}]" if f"capBMed{g}{h}" in cb else "--" for g in ("Nine", "Three")]
        L.append(f"{hl} & " + " & ".join(cells) + r" \\")
    L.append(r"\multicolumn{3}{l}{\emph{Friday's close as the mark}} \\")
    L.append(f"Absolute gap beyond 2\\%, \\% & {M['orcSNineFridayBig']} & {M['orcSThreeFridayBig']} \\\\")
    L.append(f"Haircut, loss under 1 bp, \\% & {M['lossSNineFridaySunSeventeenHairOneBp']} & {M['lossSThreeFridaySunSeventeenHairOneBp']} \\\\")
    L.append(f"Token-weekends & {M['orcSNineN']} & {M['orcSThreeN']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (RES / "tab_split.tex").write_text("\n".join(L) + "\n")
    (RES / "rev_numbers.tex").write_text("\n".join(f"\\providecommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")
    for k in sorted(M):
        print(k, M[k])


if __name__ == "__main__":
    main()
