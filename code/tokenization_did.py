#!/usr/bin/env python3
"""
Does tokenization change the underlying stock's overnight and weekend behaviour?

Staggered difference-in-differences on a weekly stock panel. A stock is treated from its tokenization date:
the earliest of Ondo Global Markets' first signed quote for it (data/onchain/ondo/gm_trades.csv.gz) and
30 June 2025 if it is a Backed xStock (tickers listed by Bybit, Gate, MEXC or Kraken, data/venues/*_x,
data/kraken/*xUSD.csv). Controls: S&P 500 constituents that were never tokenized (hard-coded below).
Only common stocks (Yahoo instrumentType EQUITY) enter; ETFs have no counterpart in the control group.

Outcomes, per stock and ordinary week (five sessions Monday to Friday after a Friday session):
  on_share   overnight variance share: sum of squared close-to-open log returns over the sum of squared
             close-to-close log returns, in percent
  gap_abs    |log(Monday open / Friday close)|, in bp
  gap_sq     squared weekend gap, in %^2
  reversal   slope of Monday's open-to-close return on the weekend gap (estimated as gap x post interaction)
  mon_vol    Monday volume over the week's volume, in percent

Estimators: two-way fixed effects (stock, week) on a post indicator; event study in quarterly bins
(quarters -4..+4, endpoints binned, -1 omitted); cohort-specific linear trends; stacked DiD by listing-month cohort against never-treated controls
(stock x stack and week x stack fixed effects). Standard errors clustered by stock throughout.

Inputs: data/stocks/<T>_1d.json (code/fetch_stock_prices.py). Usage: python3 tokenization_did.py [--fetch]
Outputs: results/td_numbers.tex, results/tab_did.tex, results/fig_did.pdf.
"""
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

logging.getLogger("fontTools").setLevel(logging.WARNING)
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RES = ROOT / "results"
XSTOCK_DATE = pd.Timestamp("2025-06-30")
WEEK_FROM, WEEK_TO = pd.Timestamp("2024-10-21"), pd.Timestamp("2026-10-12")   # Mondays; data end 16 Oct 2026
BIN_W = 13                      # event-time bins of one quarter: each holds one earnings season
PRE_BINS, POST_BINS = 4, 4      # bins -4 (and earlier) .. +4 (and later), -1 omitted
TOP_Q = 0.9

# S&P 500 constituents (2025-26); the tokenized ones are removed in controls().
SP500 = """MMM AOS AES AFL A APD AKAM ARE ALGN ALLE LNT ALL MO AMCR AEE AEP AIG AMT AWK AMP AON APA APTV ACGL ADM
AJG AIZ ATO ADSK ADP AZO AVB AVY AXON BKR BALL BAX BDX BRK-B BBY TECH BIIB BX BK BKNG BSX BMY BR BRO BF-B BLDR BG
CHRW CDNS CPT CPB CAH KMX CCL CARR CBOE CBRE CDW COR CNC CNP CF CRL CHTR CB CHD CI CINF CTAS CFG CLX CME CMS CTSH
CL CAG ED STZ COO CPRT CTVA CSGP CTRA CCI CSX CMI CVS DHR DRI DVA DAL DVN DXCM FANG DLR DG DLTR D DPZ DOV DOW DHI
DTE DUK DD EMN EBAY ECL EIX EW EA ELV ETR EOG EPAM EFX EQR ESS EL EG ES EXC EXPE EXPD EXR FFIV FDS FICO FAST FRT
FDX FIS FITB FSLR FE FTNT FTV FOXA BEN GRMN IT GEHC GEN GIS GM GPC GILD GPN GL HIG HAS HCA HSIC HSY HLT HOLX HON
HRL HST HWM HPQ HUM HBAN IEX IDXX ITW INCY IR PODD ICE IFF IP IPG IVZ INVH IQV IRM JBHT JKHY J JCI KDP KEY KMB
KIM KMI KHC KR LHX LH LW LVS LDOS LEN LYV LKQ L LULU LYB MTB MPC MKTX MAR MMC MLM MAS MTCH MKC MCK MDT MET MTD
MGM MCHP MAA MHK MOH TAP MDLZ MPWR MNST MCO MOS MSI MSCI NDAQ NTAP NWSA NI NDSN NSC NTRS NCLH NRG NVR NXPI ORLY
ODFL OMC OKE OTIS PCAR PKG PH PAYX PAYC PNR PM PSX PNW PNC POOL PPG PPL PFG PGR PLD PRU PEG PTC PSA PHM QRVO DGX
RL RJF O REG RF RSG RMD ROL ROP ROST RCL SBAC SRE SHW SPG SJM SNA LUV SWK STT STE SYK SYF SNPS SYY TROW TTWO TPR
TRGP TGT TDY TFX TXT TJX TSCO TDG TRV TRMB TFC TYL TSN USB UDR ULTA UAL UPS URI UHS VLO VTR VRSK VTRS VICI VMC
WRB WAB WBD WAT WEC WELL WST WY WTW WYNN XEL XYL YUM ZBRA ZBH ZTS""".split()

OUTCOMES = [("on_share", "OvernightShare", "Overnight"), ("gap_abs", "GapAbs", r"$|$Gap$|$"),
            ("gap_sq", "GapSq", r"Gap$^2$"), ("reversal", "Reversal", "Reversal"),
            ("mon_vol", "MonVol", "Mon.\\ vol.")]
MACROS = {}


def macro(k, v):
    MACROS["td" + k] = v


def fmt(x, nd=2):
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:,.{nd}f}"


# ---------------------------------------------------------------- treatment
def tokenized():
    g = pd.read_csv(DATA / "onchain" / "ondo" / "gm_trades.csv.gz", usecols=["ts", "symbol"])
    g["t"] = g.symbol.str[:-2].str.upper()          # NVDAon / NVDAON -> NVDA
    g["date"] = pd.to_datetime(g.ts, unit="s").dt.normalize()
    ondo = g.groupby("t").date.min()
    count = g.groupby("t").size()
    # xStocks: the first bar or trade of the token on any venue we read dates its listing (never before the
    # 30 June 2025 launch); Ondo tokens: the first signed quote
    xfirst = {}
    for v in ("bybit_x", "gate_x", "mexc_x"):
        for f_ in (DATA / "venues" / v).glob("*.csv"):
            c = pd.read_csv(f_, usecols=["t"])
            if len(c):
                d = pd.to_datetime(c.t.min(), unit="s").normalize()
                xfirst[f_.stem] = min(xfirst.get(f_.stem, d), d)
    for f_ in (DATA / "kraken").glob("*xUSD.csv"):
        c = pd.read_csv(f_, header=None, usecols=[0])
        if len(c):
            d = pd.to_datetime(c[0].min(), unit="s").normalize()
            xfirst[f_.stem[:-4]] = min(xfirst.get(f_.stem[:-4], d), d)
    xdate = pd.Series(xfirst).clip(lower=XSTOCK_DATE)
    x = set(xdate.index)
    tick = sorted(set(ondo.index) | x)
    out = pd.DataFrame(index=pd.Index(tick, name="t"))
    out["ondo"] = ondo.reindex(tick)
    out["xstock"] = [t in x for t in tick]
    out["xdate"] = xdate.reindex(tick)
    out["date"] = out[["ondo", "xdate"]].min(axis=1)
    out["count"] = count.reindex(tick).fillna(0)
    return out


def controls(tok):
    return [t for t in SP500 if t not in tok.index]


def fetch_missing(tickers):
    sys.path.insert(0, str(Path(__file__).parent))
    from fetch_stock_prices import fetch
    for t in tickers:
        if not (DATA / "stocks" / f"{t}_1d.json").exists():
            fetch(t, "1d", "2y")
            time.sleep(1)


# ---------------------------------------------------------------- weekly outcomes
def daily(t):
    p = DATA / "stocks" / f"{t}_1d.json"
    if not p.exists():
        return None, None
    j = json.loads(p.read_text())["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    idx = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").normalize()
    d = pd.DataFrame({k: q[k] for k in ("open", "close", "volume")}, index=idx.tz_localize(None))
    d = d[~d.index.duplicated(keep="last")].dropna()
    d = d[(d.open > 0) & (d.close > 0)]
    return d, j["meta"].get("instrumentType")


def weekly(t):
    d, kind = daily(t)
    if d is None or len(d) < 40:
        return None, kind
    d = d.sort_index()
    d["prev_close"] = d.close.shift()
    d["prev_day"] = pd.Series(d.index, index=d.index).shift()
    d["r_on"] = np.log(d.open / d.prev_close)
    d["r_cc"] = np.log(d.close / d.prev_close)
    d["r_oc"] = np.log(d.close / d.open)
    d["tvol"] = d.r_cc.rolling(20, min_periods=15).std().shift()   # trailing 20-session vol, to Friday
    d["week"] = d.index - pd.to_timedelta(d.index.dayofweek, unit="D")
    rows = []
    for w, x in d.groupby("week"):
        if len(x) != 5 or list(x.index.dayofweek) != [0, 1, 2, 3, 4]:
            continue
        if not pd.notna(x.prev_day.iloc[0]) or (x.index[0] - x.prev_day.iloc[0]).days != 3:
            continue                                        # Monday must follow a Friday session
        cc2 = (x.r_cc ** 2).sum()
        vol = x.volume.sum()
        gap, oc = x.r_on.iloc[0], x.r_oc.iloc[0]
        rows.append({"week": w, "on_share": 100 * (x.r_on ** 2).sum() / cc2 if cc2 > 0 else np.nan,
                     "gap": gap, "gap_abs": 1e4 * abs(gap), "gap_sq": (100 * gap) ** 2, "mon_oc": oc,
                     "mon_vol": 100 * x.volume.iloc[0] / vol if vol > 0 else np.nan,
                     "gap_norm": abs(gap) / x.tvol.iloc[0] if x.tvol.iloc[0] > 0 else np.nan,
                     "lvol": np.log(x.tvol.iloc[0]) if x.tvol.iloc[0] > 0 else np.nan})
    return pd.DataFrame(rows).assign(t=t), kind


def panel(tok, ctrl):
    frames, kinds, missing = [], {}, []
    for t in list(tok.index) + ctrl:
        w, kind = weekly(t)
        if w is None:
            missing.append(t)
            continue
        kinds[t] = kind
        frames.append(w)
    p = pd.concat(frames, ignore_index=True)
    p = p[(p.week >= WEEK_FROM) & (p.week <= WEEK_TO)]
    p["kind"] = p.t.map(kinds)
    p = p[p.kind == "EQUITY"].copy()
    p["treated"] = p.t.isin(tok.index)
    p["tdate"] = p.t.map(tok.date)
    # first treated week: the first Monday whose preceding Friday is on or after the tokenization date
    p["tweek"] = p.tdate + pd.to_timedelta((4 - p.tdate.dt.dayofweek) % 7 + 3, "D")
    p["post"] = (p.treated & (p.week >= p.tweek)).astype(int)
    # drop treated stocks with no pre-treatment week in the sample (always treated)
    pre = p[p.treated & (p.post == 0)].groupby("t").size()
    always = sorted(set(p.t[p.treated]) - set(pre.index))
    p = p[~p.t.isin(always)].copy()
    # winsorise the ratios and squared gaps at 1/99 percent
    for c in ("on_share", "gap_abs", "gap_sq", "mon_vol", "gap_norm"):
        lo, hi = p[c].quantile([0.01, 0.99])
        p[c] = p[c].clip(lo, hi)
    for c in ("gap", "mon_oc"):
        lo, hi = p[c].quantile([0.005, 0.995])
        p[c] = p[c].clip(lo, hi)
    p["e"] = ((p.week - p.tweek).dt.days // 7).where(p.treated)
    p["ebin"] = (p.e // BIN_W).clip(-PRE_BINS, POST_BINS)
    p["cohort"] = p.tweek.dt.to_period("M").astype(str).where(p.treated, "never")
    p["sid"] = p.t.astype("category").cat.codes
    p["wid"] = p.week.astype("category").cat.codes
    p["gap_pct"] = 100 * p.gap
    p["oc_pct"] = 100 * p.mon_oc
    return p, missing, always


# ---------------------------------------------------------------- estimation
def est(fit, name):
    return float(fit.coef()[name]), float(fit.se()[name])


def twfe(p, y):
    if y == "reversal":
        f = pf.feols("oc_pct ~ gap_pct + gap_pct:post + post | sid + wid", data=p, vcov={"CRV1": "sid"})
        return est(f, "gap_pct:post"), f._N
    f = pf.feols(f"{y} ~ post | sid + wid", data=p, vcov={"CRV1": "sid"})
    return est(f, "post"), f._N


def stacked(p):
    """One stack per listing-month cohort: its stocks plus the never-treated, event weeks -32..+19."""
    never = p[~p.treated]
    out = []
    for k, (c, g) in enumerate(p[p.treated].groupby("cohort")):
        tw = g.tweek.iloc[0] if g.tweek.nunique() == 1 else g.tweek.min()
        lo, hi = tw - pd.Timedelta(weeks=BIN_W * PRE_BINS), tw + pd.Timedelta(weeks=BIN_W * (POST_BINS + 1) - 1)
        s = pd.concat([g, never])
        s = s[(s.week >= lo) & (s.week <= hi)].copy()
        s["stack"] = k
        out.append(s)
    s = pd.concat(out, ignore_index=True)
    s["ss"] = s["stack"].astype(str) + "_" + s.sid.astype(str)
    s["sw"] = s["stack"].astype(str) + "_" + s.wid.astype(str)
    return s


def stk(s, y):
    if y == "reversal":
        f = pf.feols("oc_pct ~ gap_pct + gap_pct:post + post | ss + sw", data=s, vcov={"CRV1": "sid"})
        return est(f, "gap_pct:post"), f._N
    f = pf.feols(f"{y} ~ post | ss + sw", data=s, vcov={"CRV1": "sid"})
    return est(f, "post"), f._N


def event_study(d, y, fe):
    d = d.copy()
    names = []
    for b in range(-PRE_BINS, POST_BINS + 1):
        if b == -1:
            continue
        n = f"eb_{b + PRE_BINS}"
        d[n] = (d.treated & (d.ebin == b)).astype(int)
        names.append((b, n))
    f = pf.feols(f"{y} ~ {' + '.join(n for _, n in names)} | {fe}", data=d, vcov={"CRV1": "sid"})
    rows = [(b, *est(f, n)) for b, n in names] + [(-1, 0.0, 0.0)]
    r = pd.DataFrame(rows, columns=["bin", "b", "se"]).sort_values("bin")
    pre = [n for b, n in names if b < -1]
    wald = f.wald_test(R=np.eye(len(names))[[i for i, (b, _) in enumerate(names) if b < -1]])
    return r, float(wald["pvalue"]) if isinstance(wald, (dict, pd.Series)) else np.nan, pre


def add_trends(p):
    """Cohort-specific linear time trends (in years) for the treated listing-month cohorts."""
    tt = (p.week - p.week.min()).dt.days / 365.25
    names = []
    for c in sorted(p[p.treated].cohort.unique()):
        n = "tr_" + c.replace("-", "")
        p[n] = (p.cohort == c) * tt
        names.append(n)
    return names


def twfe_trend(p, y, terms):
    tr = " + ".join(terms)
    if y == "reversal":
        f = pf.feols(f"oc_pct ~ gap_pct + gap_pct:post + post + {tr} | sid + wid", data=p, vcov={"CRV1": "sid"})
        return est(f, "gap_pct:post"), f._N
    f = pf.feols(f"{y} ~ post + {tr} | sid + wid", data=p, vcov={"CRV1": "sid"})
    return est(f, "post"), f._N


def outcome_mean(p, y):
    pre = p[p.treated & (p.post == 0)]
    if y == "reversal":
        f = pf.feols("oc_pct ~ gap_pct | sid + wid", data=p[p.post == 0], vcov={"CRV1": "sid"})
        return float(f.coef()["gap_pct"])
    return float(pre[y].mean())


def factor_adjust(p, y):
    """y minus b_i x m_t, where m_t is the control-group mean of y in week t and b_i the stock's slope on m_t
    in its untreated weeks."""
    p = p.copy()
    m = p[~p.treated].groupby("week")[y].mean()
    p["m"] = p.week.map(m)
    u = p[(p.post == 0)].dropna(subset=[y, "m"])
    b = u.groupby("t").apply(lambda g: np.cov(g[y], g.m)[0, 1] / g.m.var() if len(g) >= 10 else 1.0)
    p[y + "_adj"] = p[y] - p.t.map(b).fillna(1.0) * p.m
    return p


# ---------------------------------------------------------------- main
def main():
    tok = tokenized()
    ctrl = controls(tok)
    if "--fetch" in sys.argv:
        fetch_missing(list(tok.index) + ctrl)
    p, missing, always = panel(tok, ctrl)
    print("missing price files:", len(missing), " ".join(missing))
    print("always treated (dropped):", " ".join(always))
    s = stacked(p)

    nt, nc = p[p.treated].t.nunique(), p[~p.treated].t.nunique()
    macro("NTreated", f"{nt:,}")
    macro("NControl", f"{nc:,}")
    macro("NStocks", f"{nt + nc:,}")
    macro("NStockWeeks", f"{len(p):,}")
    macro("NWeeks", f"{p.week.nunique():,}")
    macro("NCohorts", f"{p[p.treated].cohort.nunique():,}")
    macro("NXstock", f"{p[p.treated & p.t.map(tok.xstock)].t.nunique():,}")
    macro("NMissing", f"{len(missing):,}")
    macro("NAlways", f"{len(always):,}")
    macro("NStackObs", f"{len(s):,}")
    print("cohorts:", p[p.treated].groupby("cohort").t.nunique().to_dict())

    # heterogeneity: top decile of Ondo activity (quote count) among treated stocks in the sample
    tr = tok.loc[p[p.treated].t.unique()]
    cut = tr["count"].quantile(TOP_Q)
    top = set(tr.index[tr["count"] >= cut])
    p["top"] = p.t.isin(top).astype(int)
    p["post_top"] = p.post * p.top
    macro("NTop", f"{len(top):,}")

    res = {}
    terms = add_trends(p)
    for y, m, _ in OUTCOMES:
        (b, se), n = twfe(p, y)
        (bs, ses), ns = stk(s, y)
        mu = outcome_mean(p, y)
        lo, hi = (b - 1.96 * se) / abs(mu) * 100, (b + 1.96 * se) / abs(mu) * 100
        los, his = (bs - 1.96 * ses) / abs(mu) * 100, (bs + 1.96 * ses) / abs(mu) * 100
        (bt, set_), _ = twfe_trend(p, y, terms)
        lot, hit = (bt - 1.96 * set_) / abs(mu) * 100, (bt + 1.96 * set_) / abs(mu) * 100
        nst = p.t.nunique() if y != "on_share" else p.dropna(subset=[y]).t.nunique()
        res[y] = dict(b=b, se=se, bs=bs, ses=ses, mu=mu, lo=lo, hi=hi, los=los, his=his, n=n, ns=ns, nst=nst,
                      bt=bt, set=set_, lot=lot, hit=hit)
        nd = 3 if y == "reversal" else 2
        macro(m, fmt(b, nd)); macro(m + "SE", fmt(se, nd))
        macro(m + "Stk", fmt(bs, nd)); macro(m + "StkSE", fmt(ses, nd))
        macro(m + "Mean", fmt(mu, nd))
        macro(m + "LoPct", fmt(lo, 1)); macro(m + "HiPct", fmt(hi, 1))
        macro(m + "StkLoPct", fmt(los, 1)); macro(m + "StkHiPct", fmt(his, 1))
        macro(m + "BoundPct", fmt(max(abs(lo), abs(hi)), 1))
        macro(m + "StkBoundPct", fmt(max(abs(los), abs(his)), 1))
        macro(m + "N", f"{n:,}")
        macro(m + "Trend", fmt(bt, nd)); macro(m + "TrendSE", fmt(set_, nd))
        macro(m + "TrendLo", fmt(bt - 1.96 * set_, nd)); macro(m + "TrendHi", fmt(bt + 1.96 * set_, nd))
        macro(m + "TrendLoPct", fmt(lot, 1)); macro(m + "TrendHiPct", fmt(hit, 1))
        macro(m + "TrendBoundPct", fmt(max(abs(lot), abs(hit)), 1))
        print(f"          trend {bt:8.3f} ({set_:.3f})  CI% [{lot:6.1f},{hit:6.1f}]")
        macro(m + "Lo", fmt(b - 1.96 * se, nd)); macro(m + "Hi", fmt(b + 1.96 * se, nd))
        macro(m + "StkLo", fmt(bs - 1.96 * ses, nd)); macro(m + "StkHi", fmt(bs + 1.96 * ses, nd))
        print(f"{y:9s} TWFE {b:8.3f} ({se:.3f})  STK {bs:8.3f} ({ses:.3f})  mean {mu:8.3f}  "
              f"CI% [{lo:6.1f},{hi:6.1f}]  stkCI% [{los:6.1f},{his:6.1f}]  N {n} / {ns}")

        # heterogeneity
        if y == "reversal":
            f = pf.feols("oc_pct ~ gap_pct + gap_pct:post + gap_pct:post_top + post + post_top | sid + wid",
                         data=p, vcov={"CRV1": "sid"})
            kb, kt = "gap_pct:post", "gap_pct:post_top"
        else:
            f = pf.feols(f"{y} ~ post + post_top | sid + wid", data=p, vcov={"CRV1": "sid"})
            kb, kt = "post", "post_top"
        rb, rse = est(f, kb)
        db, dse = est(f, kt)
        V = f._vcov
        names = list(f.coef().index)
        i, j = names.index(kb), names.index(kt)
        tse = float(np.sqrt(V[i, i] + V[j, j] + 2 * V[i, j]))
        macro(m + "Rest", fmt(rb, nd)); macro(m + "RestSE", fmt(rse, nd))
        macro(m + "Top", fmt(rb + db, nd)); macro(m + "TopSE", fmt(tse, nd))
        macro(m + "TopDiff", fmt(db, nd)); macro(m + "TopDiffSE", fmt(dse, nd))
        res[y].update(top=rb + db, topse=tse, rest=rb, restse=rse, diff=db, diffse=dse)
        print(f"          rest {rb:8.3f} ({rse:.3f})  top {rb + db:8.3f} ({tse:.3f})  diff {db:8.3f} ({dse:.3f})")

    # scale: is the gap result volatility? gap over trailing volatility, log trailing volatility, and the gap
    # with log trailing volatility as a control
    for y, m in (("gap_norm", "GapNorm"), ("lvol", "LogVol")):
        (b, se), n = twfe(p, y)
        (bs, ses), _ = stk(s, y)
        mu = float(p[p.treated & (p.post == 0)][y].mean())
        macro(m, fmt(b, 3)); macro(m + "SE", fmt(se, 3)); macro(m + "Stk", fmt(bs, 3)); macro(m + "StkSE", fmt(ses, 3))
        macro(m + "Mean", fmt(mu, 3))
        if y == "gap_norm":
            macro(m + "LoPct", fmt((b - 1.96 * se) / mu * 100, 1)); macro(m + "HiPct", fmt((b + 1.96 * se) / mu * 100, 1))
            macro(m + "StkLoPct", fmt((bs - 1.96 * ses) / mu * 100, 1))
            macro(m + "StkHiPct", fmt((bs + 1.96 * ses) / mu * 100, 1))
        else:
            macro(m + "Pct", fmt(100 * (np.exp(b) - 1), 1)); macro(m + "StkPct", fmt(100 * (np.exp(bs) - 1), 1))
        print(f"{y:9s} TWFE {b:8.3f} ({se:.3f})  STK {bs:8.3f} ({ses:.3f})  mean {mu:8.3f}")
    for y, m in (("gap_abs", "GapAbsVolCtl"), ("on_share", "OvernightShareVolCtl")):
        f = pf.feols(f"{y} ~ post + lvol | sid + wid", data=p, vcov={"CRV1": "sid"})
        b, se = est(f, "post")
        fs = pf.feols(f"{y} ~ post + lvol | ss + sw", data=s, vcov={"CRV1": "sid"})
        bs, ses = est(fs, "post")
        mu = res[y]["mu"]
        macro(m, fmt(b, 2)); macro(m + "SE", fmt(se, 2)); macro(m + "Stk", fmt(bs, 2)); macro(m + "StkSE", fmt(ses, 2))
        macro(m + "StkLoPct", fmt((bs - 1.96 * ses) / mu * 100, 1))
        macro(m + "StkHiPct", fmt((bs + 1.96 * ses) / mu * 100, 1))
        print(f"{y:9s} +lvol TWFE {b:8.3f} ({se:.3f})  STK {bs:8.3f} ({ses:.3f})")

    # stock-specific loadings on the control-group mean of each outcome, estimated on untreated weeks only:
    # high-beta treated stocks react more to market-wide weekend news, which week effects alone do not absorb
    for y, m, _ in OUTCOMES:
        if y == "reversal":
            continue
        pa = factor_adjust(p, y)
        sa = stacked(pa)
        (b, se), _ = twfe(pa, y + "_adj")
        (bs, ses), _ = stk(sa, y + "_adj")
        mu = res[y]["mu"]
        res[y].update(bf=b, sef=se, bsf=bs, sesf=ses, lof=(bs - 1.96 * ses) / mu * 100, hif=(bs + 1.96 * ses) / mu * 100)
        macro(m + "Fac", fmt(b, 2)); macro(m + "FacSE", fmt(se, 2))
        macro(m + "FacStk", fmt(bs, 2)); macro(m + "FacStkSE", fmt(ses, 2))
        macro(m + "FacStkLoPct", fmt(res[y]["lof"], 1)); macro(m + "FacStkHiPct", fmt(res[y]["hif"], 1))
        macro(m + "FacStkBoundPct", fmt(max(abs(res[y]["lof"]), abs(res[y]["hif"])), 1))
        print(f"{y:9s} factor-adj TWFE {b:8.3f} ({se:.3f})  STK {bs:8.3f} ({ses:.3f})  "
              f"stkCI% [{res[y]['lof']:6.1f},{res[y]['hif']:6.1f}]")
        if y in ("on_share", "gap_abs"):
            e, pv, _ = event_study(pa, y + "_adj", "sid + wid")
            res[y]["es_fac"] = e
            macro(m + "FacPreP", fmt(pv, 3))
            print(e.to_string(), "\npre-trend p factor-adj", pv)

    # event studies for every outcome except the reversal slope: pre-trend tests, size and sign of the pre bins
    es_t, pv_t, _ = event_study(p, "on_share", "sid + wid")
    es_s, pv_s, _ = event_study(s, "on_share", "ss + sw")
    print(es_t.to_string(), "\npre-trend p TWFE", pv_t)
    print(es_s.to_string(), "\npre-trend p stacked", pv_s)
    macro("PreTrendP", fmt(pv_t, 2))
    macro("PreTrendPStk", fmt(pv_s, 2))
    macro("EsPreMaxAbs", fmt(es_s[es_s.bin < -1].b.abs().max(), 2))
    es_by = {}
    for y, m, _ in OUTCOMES:
        if y == "reversal":
            continue
        e, pv, _ = event_study(p, y, "sid + wid")
        es_by[y] = e
        pre = e[e.bin < -1]
        nd = 2
        macro(m + "PreP", fmt(pv, 3))
        macro(m + "PreMean", fmt(pre.b.mean(), nd))
        macro(m + "PreMaxAbs", fmt(pre.b.abs().max(), nd))
        macro(m + "PrePos", f"{int((pre.b > 0).sum())}")
        macro(m + "PreSig", f"{int(((pre.b.abs() / pre.se.replace(0, np.nan)) > 1.96).sum())}")
        macro(m + "PreBins", f"{len(pre)}")
        post = e[e.bin >= 0]
        macro(m + "PostMean", fmt(post.b.mean(), nd))
        print(y, "pre p", round(pv, 4), "pre mean", round(pre.b.mean(), 3), "pre sig bins", int(((pre.b.abs() / pre.se.replace(0, np.nan)) > 1.96).sum()), "of", len(pre))
    write_table(res, p)
    figure(es_t, es_s, es_by.get('gap_abs'))
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MACROS.items())]
    (RES / "td_numbers.tex").write_text("\n".join(lines) + "\n")


def write_table(res, p):
    cols = [lab for _, _, lab in OUTCOMES]
    keys = [y for y, _, _ in OUTCOMES]

    def nd(y):
        return 3 if y == "reversal" else 2

    def t(x, k):
        v = fmt(x, k)
        return "$-$" + v[1:] if v.startswith("-") else v

    def row(name, f):
        return name + " & " + " & ".join(f(y, res[y]) for y in keys) + r" \\"
    L = [r"\begin{table}[t]", r"\centering", r"\small",
         r"\caption{Tokenization and the underlying stock. Overnight share and Monday volume in percent, $|$gap$|$ in bp, gap$^2$ in $\%^2$. Bound: largest end of the 95\% interval as a share of the pre-listing mean.}",
         r"\label{tab:did}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l" + "r" * len(keys) + "}",
         r"\toprule", " & " + " & ".join(cols) + r" \\", r"\midrule",
         row("TWFE", lambda y, r: t(r["b"], nd(y))),
         row("", lambda y, r: f"({t(r['se'], nd(y))})"),
         row("Stacked", lambda y, r: t(r["bs"], nd(y))),
         row("", lambda y, r: f"({t(r['ses'], nd(y))})"),
         row("Cohort trends", lambda y, r: t(r["bt"], nd(y))),
         row("", lambda y, r: f"({t(r['set'], nd(y))})"),
         r"\midrule",
         row("Mean", lambda y, r: t(r["mu"], nd(y))),
         row(r"TWFE bound, \%", lambda y, r: "---" if y == "reversal"
             else t(max(abs(r['lo']), abs(r['hi'])), 1)),
         row(r"Stacked bound, \%", lambda y, r: "---" if y == "reversal"
             else t(max(abs(r['los']), abs(r['his'])), 1)),
         row(r"Trends bound, \%", lambda y, r: "---" if y == "reversal"
             else t(max(abs(r['lot']), abs(r['hit'])), 1)),
         row("Stock-weeks", lambda y, r: f"{r['n']:,}"),
         row("Stocks", lambda y, r: f"{r['nst']:,}"),
         r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (RES / "tab_did.tex").write_text("\n".join(L) + "\n")


def figure(es_t, es_s, es_gap=None):
    """Two files: event-time coefficients of the overnight share (stacked and TWFE) and of the absolute Monday
    gap (TWFE); subcaptions are set in LaTeX."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import palette as Pl
    Pl.setup()
    ticks = [("$\\leq$" if b == -PRE_BINS else "$\\geq$" if b == POST_BINS else "") + str(b) for b in range(-PRE_BINS, POST_BINS + 1)]
    for name, series, ylab in (("fig_did_a.pdf", ((es_s, 0.0, Pl.NAVY, "Stacked"), (es_t, 0.18, Pl.SKY, "TWFE")), "Overnight share, pp"),
                               ("fig_did_b.pdf", ((es_gap, 0.0, Pl.NAVY, "TWFE"),) if es_gap is not None else (), "|Monday gap|, bp")):
        if not series:
            continue
        fig, ax = plt.subplots(figsize=(Pl.COL_W, 1.5))
        ax.axhline(0, color=Pl.GREY, lw=0.6)
        ax.axvline(-0.5, color=Pl.GREY, lw=0.6, ls=":")
        for es, dx, col, lab in series:
            x = es.bin.to_numpy() + dx
            ax.errorbar(x, es.b, yerr=1.96 * es.se, fmt="o", ms=2.5, color=col, elinewidth=0.8, capsize=0, label=lab)
        ax.set_xlabel("Quarters relative to tokenization")
        ax.set_ylabel(ylab)
        ax.set_xticks(range(-PRE_BINS, POST_BINS + 1))
        ax.set_xticklabels(ticks)
        if len(series) > 1:
            ax.legend(loc="lower left", ncol=2)
        fig.savefig(RES / name)
        plt.close(fig)


if __name__ == "__main__":
    main()
