#!/usr/bin/env python3
"""
Tokenized stocks: primary-market hours and weekend prices.

Inputs: Ondo GMTokenManager primary trades (code/stocks_primary.py), receipts of secondary trades
(code/fetch_receipts.py), Yahoo Finance prices (code/fetch_stock_prices.py).
Outputs: results/stk_numbers.tex (macros), results/*.pdf (figures), results/tab_*.tex.
"""
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RES = ROOT / "results"
NY = ZoneInfo("America/New_York")
SWITCH = pd.Timestamp("2026-06-12 20:56:35", tz="UTC")   # issuanceHours -> IssuanceHoursAlwaysOpen (block 25,303,915)
DARK_START = pd.Timedelta("4h")   # the dark window opens at 20:00 New York, four hours after the 16:00 close
# The contract allowed weekend issuance from SWITCH, but the quoting engine first signed dark-window quotes on
# Friday 19 June 2026 at 20:06 New York, on Ethereum and BNB Chain alike: weekends from then on are treated.
ENGINE_START = pd.Timestamp("2026-06-20 00:00", tz="UTC")
SAMPLE_END = pd.Timestamp("2026-10-17 00:00", tz="UTC")


def is_post(t_close):
    """A weekend is treated if its dark window (from Friday 20:00 New York) starts at or after the first
    weekend on which the issuer quoted."""
    return t_close + DARK_START >= ENGINE_START
MACROS = {}


def macro(name, value):
    MACROS[name] = value


def dark(t):
    """Friday 20:00 to Sunday 20:00 New York: the hours in which no US equity venue (exchange, extended
    sessions or overnight ATS) trades, and in which Ondo's 24/5 contract blocked issuance (its timezone
    offset was 0 in daylight-saving time and -1 hour in winter). t: Series or DatetimeIndex (UTC)."""
    ny = t.tz_convert(NY) if isinstance(t, pd.DatetimeIndex) else t.dt.tz_convert(NY)
    a = ny if isinstance(ny, pd.DatetimeIndex) else ny.dt
    h = a.hour + a.minute / 60
    d = a.dayofweek
    return ((d == 4) & (h >= 20)) | (d == 5) | ((d == 6) & (h < 20))


# ---------------------------------------------------------------- underlying prices
def stock_daily(t):
    j = json.loads((DATA / "stocks" / f"{t}_1d.json").read_text())["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    d = pd.DataFrame({"open": q["open"], "close": q["close"]},
                     index=pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert(NY).normalize().date)
    d = d.dropna()
    d.index = pd.to_datetime(d.index)
    return d


def stock_hourly(t):
    j = json.loads((DATA / "stocks" / f"{t}_1h.json").read_text())["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    # Yahoo stamps bars at their start; index them at their end so that no price is used before it exists
    t = pd.to_datetime(j["timestamp"], unit="s", utc=True) + pd.Timedelta("1h")
    return pd.DataFrame({"close": q["close"]}, index=t).dropna()


def closures(daily, min_days=3):
    """Exchange closures of at least min_days calendar days between consecutive sessions: Friday close
    (16:00 New York) to Monday open (09:30 New York), with the closing and opening prices."""
    rows = []
    dates = daily.index
    for a, b in zip(dates[:-1], dates[1:]):
        if (b - a).days >= min_days:
            rows.append({"close_day": a, "open_day": b,
                         "t_close": pd.Timestamp(a.year, a.month, a.day, 16, 0, tz=NY).tz_convert("UTC"),
                         "t_open": pd.Timestamp(b.year, b.month, b.day, 9, 30, tz=NY).tz_convert("UTC"),
                         "p_close": daily.loc[a, "close"], "p_open": daily.loc[b, "open"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- primary quotes
def primary():
    df = pd.read_csv(DATA / "onchain" / "ondo" / "gm_trades.csv.gz")
    df["time"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df = df[df["time"] < SAMPLE_END]
    if "chain" not in df:
        df["chain"] = "eth"
    df["ticker"] = df["symbol"].str.upper().str.replace(r"ON$", "", regex=True)
    return df


def window(x, ts, width="3h"):
    """Trades of one token in (ts - width, ts]; x is indexed by time."""
    i0, i1 = x.index.searchsorted(ts - pd.Timedelta(width), side="right"), x.index.searchsorted(ts, side="right")
    return x.iloc[i0:i1]


CHECKPOINTS = {"Fri 20:00": 20, "Sat 12:00": 36, "Sun 12:00": 60, "Sun 20:00": 68}


def checkpoints(c):
    """Checkpoint times (UTC) for one closure: hours after the closing day's midnight in New York, plus
    Monday 03:30 (before pre-market) and 09:00 (end of pre-market) on the opening day."""
    d0 = pd.Timestamp(c.close_day.year, c.close_day.month, c.close_day.day, tz=NY)
    o0 = pd.Timestamp(c.open_day.year, c.open_day.month, c.open_day.day, tz=NY)
    cp = {k: (d0 + pd.Timedelta(hours=h)).tz_convert("UTC") for k, h in CHECKPOINTS.items()}
    cp["Mon 03:30"] = (o0 + pd.Timedelta("3h30min")).tz_convert("UTC")
    cp["Mon 09:00"] = (o0 + pd.Timedelta("9h")).tz_convert("UTC")
    return cp


def closure_panel(df, min_trades=1, col="price"):
    """One row per token and exchange closure: the weekend gap g = ln(open/close), the issuer's base quote
    B (median primary price in the last regular hour before the close, which carries the token's dividend
    multiplier), and the issuer's quote at each checkpoint as ln(Q/B)."""
    rows = []
    for tk, x in df.groupby("ticker"):
        if not (DATA / "stocks" / f"{tk}_1d.json").exists():
            continue
        x = x.set_index("time").sort_index()
        try:
            cl = closures(stock_daily(tk))
        except Exception:  # noqa: BLE001
            continue
        cl = cl[(cl.t_close > x.index[0]) & (cl.t_open < x.index[-1])]
        for _, c in cl.iterrows():
            base = window(x, c.t_close, "1h")
            if len(base) < min_trades:
                continue
            B = base[col].median()
            r = {"ticker": tk, "close_day": c.close_day, "t_close": c.t_close, "g": np.log(c.p_open / c.p_close),
                 "span": (c.open_day - c.close_day).days,
                 "B": B, "mult": B / c.p_close, "post": is_post(c.t_close)}
            wk = x[(x.index > c.t_close) & (x.index < c.t_open)]
            r["n_closed"] = len(wk)
            for k, ts in checkpoints(c).items():
                w = window(x, ts)
                r[k] = np.log(w["price"].median() / B) if len(w) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def capture(P, col, by="close_day", n_boot=2000, seed=0):
    """Weekend capture: slope of the checkpoint move on the weekend gap, pooled over tokens and closures,
    with a bootstrap over closure dates (gaps are correlated across tokens within a weekend)."""
    z = P.dropna(subset=[col])
    if len(z) < 10:
        return dict(n=len(z), k=np.nan, lo=np.nan, hi=np.nan, n_w=z[by].nunique())
    k = np.cov(z[col], z["g"])[0, 1] / np.var(z["g"], ddof=1)
    rng = np.random.default_rng(seed)
    groups = {d: g for d, g in z.groupby(by)}
    keys = list(groups)
    ks = []
    for _ in range(n_boot):
        s = pd.concat([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        ks.append(np.cov(s[col], s["g"])[0, 1] / np.var(s["g"], ddof=1))
    return dict(n=len(z), k=k, lo=np.percentile(ks, 2.5), hi=np.percentile(ks, 97.5), n_w=len(keys))


def half_spreads(df, max_gap="5min"):
    """Issuer half-spread from mints and redemptions of the same token within max_gap of each other:
    ln(mint price / redemption price) / 2."""
    out = []
    for tk, x in df.groupby("asset"):
        m = x[x.side == 0].sort_values("time")
        r = x[x.side == 1].sort_values("time")
        if m.empty or r.empty:
            continue
        j = pd.merge_asof(m[["time", "price"]], r[["time", "price"]].rename(columns={"price": "rp", "time": "rt"}),
                          left_on="time", right_on="rt", direction="nearest", tolerance=pd.Timedelta(max_gap))
        j = j.dropna()
        j["hs"] = np.log(j["price"] / j["rp"]) / 2
        # drop pairs that straddle a session boundary, when the quote reprices
        j = j[dark(j["time"]) == dark(j["rt"])]
        out.append(j[["time", "hs"]])
    s = pd.concat(out)
    ny = s["time"].dt.tz_convert(NY)
    hour = ny.dt.hour + ny.dt.minute / 60
    s["session"] = np.where(dark(s["time"]), "weekend",
                            np.where((hour >= 9.5) & (hour < 16), "regular", "extended"))
    s["post"] = s["time"] > ENGINE_START
    return s


def weekend_flow(df, P):
    """Primary trades on Saturdays and Sundays (New York) after the switch: signed flow per token and
    closure, and the traders' gain per dollar marked to Monday's open in token units, B*exp(g)."""
    rows = []
    for tk, x in df[df.time > SWITCH].groupby("ticker"):
        p = P[(P.ticker == tk) & P.post]
        if p.empty:
            continue
        x = x.set_index("time").sort_index()
        for _, c in p.iterrows():
            w = x[(x.index > c.t_close) & (x.index < c.t_close + pd.Timedelta("66h"))]
            w = w[dark(w.index)]
            if w.empty:
                continue
            sgn = np.where(w.side == 0, 1.0, -1.0)
            gain = sgn * (c.B * np.exp(c.g) / w.price - 1) * w.usd
            rows.append({"ticker": tk, "close_day": c.close_day, "g": c.g, "usd": w.usd.sum(),
                         "net": (sgn * w.usd).sum(), "n": len(w), "gain": gain.sum()})
    return pd.DataFrame(rows)


INDEX_ETF = {"SPY", "IVV", "VOO", "QQQ", "IWM", "ITOT", "VTI", "IWF", "DIA", "IJH", "IWN", "VTV"}
LEVERED = {"TQQQ", "SQQQ", "SOXL", "SOXS", "UPRO", "SPXU"}
FUT_MAP = {"SPY": "ES", "IVV": "ES", "VOO": "ES", "ITOT": "ES", "VTI": "ES", "QQQ": "NQ"}   # unlevered, same index
GRID = ([("Fri", h) for h in (17, 18, 20, 22)] + [("Sat", h) for h in (6, 12, 18)] +
        [("Sun", h) for h in (6, 12, 16, 17, 18, 19, 20, 21, 22, 23)] + [("Mon", h) for h in range(0, 10)])
DAY = {"Fri": -3, "Sat": -2, "Sun": -1, "Mon": 0}


def instrument(t):
    j = json.loads((DATA / "stocks" / f"{t}_1d.json").read_text())["chart"]["result"][0]["meta"]
    return j.get("instrumentType")


def kind(t):
    if t in LEVERED:
        return "other"
    if t in INDEX_ETF:
        return "index"
    try:
        return "stock" if instrument(t) == "EQUITY" else "other"
    except Exception:  # noqa: BLE001
        return "other"


def agg_price(w, how):
    if how == "last":
        return float(w["price"].iloc[-1])
    if how == "vwap" and "w" in w:
        return float(np.average(w["price"], weights=w["w"]))
    return float(w["price"].median())


def hourly_panel(series, width="1h", min_base=1, how="median", holidays=False):
    """series: {ticker: DataFrame with 'price', time index}. One row per ticker and ordinary weekend (Friday
    close to Monday open): the gap g and ln(price/B) at each hour of GRID (New York), B being the median
    price in the hour before Friday's close."""
    rows = []
    for tk, x in series.items():
        if not (DATA / "stocks" / f"{tk}_1d.json").exists() or x.empty:
            continue
        cl = closures(stock_daily(tk))
        span = (cl.open_day - cl.close_day).dt.days
        cl = cl[(cl.t_close > x.index[0]) & (cl.t_open < x.index[-1]) & ((span >= 3) if holidays else (span == 3))]
        k = kind(tk)
        for _, c in cl.iterrows():
            base = window(x, c.t_close, "1h")
            if len(base) < min_base:
                continue
            B = agg_price(base, how)
            o0 = pd.Timestamp(c.open_day.year, c.open_day.month, c.open_day.day, tz=NY)
            r = {"ticker": tk, "kind": k, "close_day": c.close_day, "t_close": c.t_close, "post": is_post(c.t_close),
                 "g": np.log(c.p_open / c.p_close)}
            for d, h in GRID:
                ts = (o0 + pd.Timedelta(days=DAY[d], hours=h)).tz_convert("UTC")
                w = window(x, ts, width)
                r[f"{d} {h:02d}"] = np.log(agg_price(w, how) / B) if len(w) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- other series
def kraken():
    out = {}
    for f in sorted((DATA / "kraken").glob("*USD.csv")):
        k = pd.read_csv(f, header=None, names=["t", "price", "volume", "side", "otype"])
        k["time"] = pd.to_datetime(k["t"], unit="s", utc=True)
        k["usd"] = k["price"] * k["volume"]
        out[f.name[:-8]] = k.set_index("time").sort_index()
    return out


def futures():
    out = {}
    for f, u in (("ES=F", "SPY"), ("NQ=F", "QQQ")):
        j = json.loads((DATA / "stocks" / f"{f}_1h.json").read_text())["chart"]["result"][0]
        t = pd.to_datetime(j["timestamp"], unit="s", utc=True) + pd.Timedelta("1h")   # bar end
        s = pd.Series(j["indicators"]["quote"][0]["close"], index=t).dropna()
        out[u] = pd.DataFrame({"price": s})
    return out


SAMPLE_CLOSED, SAMPLE_OPEN = 0.30, 0.03
# receipt sampling rates for Ondo secondary trades (code/sample_receipts.py)
ACT_START = pd.Timestamp("2026-02-01", tz="UTC")   # Kraken's xStocks books trade on weekends from early 2026


def closed_hours(t):
    ny = t.dt.tz_convert(NY)
    h = ny.dt.hour + ny.dt.minute / 60
    d = ny.dt.dayofweek
    return (d >= 5) | ((d == 4) & (h >= 16)) | ((d == 0) & (h < 9.5))


def secondary_ondo():
    d = pd.read_csv(DATA / "onchain" / "ondo" / "secondary_on.csv.gz")
    d["time"] = pd.to_datetime(d["time"], utc=True)
    out = []
    for tk, x in d.groupby("ticker"):
        h = stock_hourly(tk)["close"]
        x = x.sort_values("time")
        x["ratio"] = x["price"] / h.reindex(x["time"], method="ffill").values
        out.append(x)
    d = pd.concat(out)
    d = d[(d["ratio"] > 0.8) & (d["ratio"] < 1.25) & (d["usd"] >= 1)].copy()
    d["w"] = np.where(closed_hours(d["time"]), 1 / SAMPLE_CLOSED, 1 / SAMPLE_OPEN)
    return d


def boot_ci(groups, stat, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    keys = list(groups)
    vals = []
    for _ in range(n_boot):
        s = pd.concat([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        vals.append(stat(s))
    return np.nanpercentile(vals, 2.5), np.nanpercentile(vals, 97.5)


def fmt(x, nd=2):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def write_macros():
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MACROS.items())]
    (RES / "stk_numbers.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- figures
def hour_axis():
    """GRID hours as hours relative to Monday 00:00 New York."""
    return np.array([DAY[d] * 24 + h for d, h in GRID])


def fig_capture(curves, path, min_n=10):
    import matplotlib.pyplot as plt
    import palette as Pl
    Pl.setup()
    fig, ax = plt.subplots(figsize=(Pl.COL_W, 1.75))
    x = hour_axis()
    ax.axvspan(-72 + 20, -4, color=Pl.GREY, alpha=0.22, lw=0)
    for name, col, ls, mk in (("Venue price (Kraken xStocks)", Pl.AMBER, "-", "s"), ("Index futures", Pl.INK, "--", None)):
        c = curves[(name, "index")]
        m = np.isfinite(c["k"]) & (c["n"] >= min_n)
        ax.plot(x[m], c["k"][m], color=col, ls=ls, label=name, marker=mk, ms=1.8)
        ax.fill_between(x[m], c["lo"][m], c["hi"][m], color=col, alpha=0.12, lw=0)
    for v, lab, ha, y in ((-6, "futures open ", "right", -0.2), (4, " pre-market", "left", -0.2)):
        ax.axvline(v, color=Pl.GREY, lw=0.5, ls=":")
        ax.text(v, y, lab, fontsize=5.5, color=Pl.GREY, ha=ha, va="top")
    ax.axhline(0, color=Pl.INK, lw=0.4)
    ax.axhline(1, color=Pl.INK, lw=0.4, ls=":")
    ax.set_xticks([-52, -36, -24, -4, 9.5])
    ax.set_xticklabels(["Fri 20", "Sat 12", "Sun 0", "Sun 20", "Mon 9:30"])
    ax.set_xlim(-56, 10.5)
    ax.set_ylim(-0.35, 1.4)
    ax.set_ylabel("Share of weekend gap")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02))
    fig.savefig(path)
    plt.close(fig)


def fig_hook(curves, path, min_n=10):
    import matplotlib.pyplot as plt
    import palette as Pl
    Pl.setup()
    fig, ax = plt.subplots(figsize=(Pl.COL_W, 1.75))
    x = hour_axis()
    ax.axvspan(-72 + 20, -4, color=Pl.GREY, alpha=0.22, lw=0)
    # 95% intervals as error bars at the hours we estimate; offset so the two sets do not overlap
    for name, col, mk, dx in (("Issuer quote (Ondo)", Pl.NAVY, "o", -0.25), ("Venue price (Kraken xStocks)", Pl.AMBER, "s", 0.25)):
        c = curves[(name, "stock")]
        m = np.isfinite(c["k"]) & (c["n"] >= min_n)
        ax.plot(x[m] + dx, c["k"][m], color=col, label=name, marker=mk, ms=1.8, lw=0.8)
        ax.errorbar(x[m] + dx, c["k"][m], yerr=[c["k"][m] - c["lo"][m], c["hi"][m] - c["k"][m]],
                    fmt="none", ecolor=col, elinewidth=0.5, capsize=0, alpha=0.6)
    ax.axhline(0, color=Pl.INK, lw=0.4)
    ax.axhline(1, color=Pl.INK, lw=0.4, ls=":")
    ax.set_xticks([-52, -36, -24, -4, 9.5])
    ax.set_xticklabels(["Fri 20", "Sat 12", "Sun 0", "Sun 20", "Mon 9:30"])
    ax.set_xlim(-56, 10.5)
    ax.set_ylim(-0.35, 1.4)
    ax.set_ylabel("Share of weekend gap")
    ax.legend(loc="upper left", ncol=1, bbox_to_anchor=(0.0, 1.02))
    fig.savefig(path)
    plt.close(fig)


def band_test(df, sec, tol_min="10min"):
    """Each priced Ondo venue trade against the issuer's nearest mint and redemption prices for the same
    token within tol_min: inside the band if redemption price <= venue price <= mint price (Prop. 1(i)
    with the venue fee absorbed), and its log distance outside the band otherwise."""
    out = []
    for tk, x in sec.groupby("ticker"):
        q = df[(df.ticker == tk) & (df.chain == "eth")]     # issuer access on the venue's own chain
        m = q[q.side == 0][["time", "price"]].rename(columns={"price": "mint", "time": "tm"}).sort_values("tm")
        r = q[q.side == 1][["time", "price"]].rename(columns={"price": "redeem", "time": "tr"}).sort_values("tr")
        x = x.sort_values("time")
        j = pd.merge_asof(x, m, left_on="time", right_on="tm", direction="nearest", tolerance=pd.Timedelta(tol_min))
        j = pd.merge_asof(j.sort_values("time"), r, left_on="time", right_on="tr", direction="nearest",
                          tolerance=pd.Timedelta(tol_min))
        out.append(j.dropna(subset=["mint", "redeem"]))
    J = pd.concat(out)
    J["above"] = np.log(J["price"] / J["mint"]).clip(lower=0) * 1e4
    J["below"] = np.log(J["redeem"] / J["price"]).clip(lower=0) * 1e4
    J["outside"] = J["above"] + J["below"]
    J["dark"] = dark(J["time"])
    J["post"] = J["time"] > ENGINE_START
    return J


def fig_event(weekly, path):
    """Dark-window activity by week around the switch: issuer trades and value (a), and the dark-window
    share of on-chain venue trades for Ondo and of Kraken xStocks trades (b)."""
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import palette as Pl
    Pl.setup()
    fig, axes = plt.subplots(1, 2, figsize=(Pl.FULL_W, 1.7))
    a = weekly["primary_usd"]
    axes[0].bar(a.index, a.values / 1e6, width=5, color=Pl.NAVY)
    axes[0].set_ylabel("\\$m per week")
    for name, col in (("Ondo venues", Pl.GREEN), ("Kraken xStocks", Pl.AMBER)):
        s = weekly[name]
        axes[1].plot(s.index, s.values * 100, color=col, label=name, marker="o", ms=1.6, lw=0.9)
    axes[1].set_ylabel("Share of trades (%)")
    axes[1].legend(loc="upper left")
    for ax, t in zip(axes, ("(a) Ondo primary trades in the dark window", "(b) Dark-window share of secondary trades")):
        ax.axvline(ENGINE_START, color=Pl.RED, lw=0.7, ls="--")
        ax.set_title(t, loc="left")
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.set_xlim(ACT_START, weekly["primary_usd"].index.max() + pd.Timedelta("7D"))
    fig.savefig(path)
    plt.close(fig)


def fig_spread_week(S, path):
    """Issuer half-spread by hour of the week (New York) after the switch, 12 July excluded as in Table
    tab:spread."""
    import matplotlib.pyplot as plt
    import palette as Pl
    Pl.setup()
    S = S[S["time"].dt.tz_convert(NY).dt.date != pd.Timestamp("2026-07-12").date()]
    ny = S["time"].dt.tz_convert(NY)
    S = S.assign(how=ny.dt.dayofweek * 24 + ny.dt.hour)
    fig, ax = plt.subplots(figsize=(Pl.COL_W, 1.6))
    ax.axvspan(4 * 24 + 20, 6 * 24 + 20, color=Pl.GREY, alpha=0.12, lw=0)
    for pp, col, lab in ((True, Pl.NAVY, "after the switch"),):
        z = S[S.post == pp].groupby("how")["hs"].agg(["median", "size"])
        z = z[z["size"] >= 30].reindex(range(168))
        ax.plot(z.index, z["median"] * 1e4, color=col, label=lab, lw=0.9)
    ax.set_xticks([d * 24 for d in range(8)])
    ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", ""])
    ax.set_xlim(0, 168)
    ax.set_ylabel("Half-spread (bp)")
    ax.set_ylim(0, 15)
    ax.text(5 * 24 + 20, 13.5, "dark window", fontsize=6, ha="center", color=Pl.INK)
    fig.savefig(path)
    plt.close(fig)


def paired_diff(Q, K, lab, kd="stock", n_boot=500):
    J = Q.merge(K, on=["ticker", "close_day"], suffixes=("_q", "_k"))
    J = J[J.kind_q == kd].dropna(subset=[f"{lab}_q", f"{lab}_k"]).rename(columns={"g_q": "g"})
    if len(J) < 10:
        return dict(k=np.nan, lo=np.nan, hi=np.nan, n=len(J))
    J = J.assign(d=J[f"{lab}_q"] - J[f"{lab}_k"])
    k = np.cov(J.d, J.g)[0, 1] / np.var(J.g, ddof=1)
    lo, hi = boot_ci({d: g for d, g in J.groupby("close_day")}, lambda q: np.cov(q.d, q.g)[0, 1] / np.var(q.g, ddof=1), n_boot)
    return dict(k=k, lo=lo, hi=hi, n=len(J))


def fig_activity(weekly, path):
    import matplotlib.pyplot as plt
    import palette as Pl
    Pl.setup()
    fig, ax = plt.subplots(figsize=(Pl.COL_W, 1.8))
    for name, col in (("Ondo primary", Pl.NAVY), ("Ondo venues", Pl.GREEN), ("Kraken xStocks", Pl.AMBER)):
        s = weekly[name]
        ax.plot(s.index, s.values * 100, color=col, label=name, lw=0.9)
    ax.axvline(SWITCH, color=Pl.RED, lw=0.7, ls="--")
    ax.text(SWITCH, ax.get_ylim()[1] * 0.95, " 24/7 issuance", color=Pl.RED, fontsize=6, va="top")
    ax.set_ylabel("Weekend share of trades (%)")
    ax.legend(loc="upper left", ncol=1)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- shared helpers
def session_of(t):
    ny = t.dt.tz_convert(NY)
    hour = ny.dt.hour + ny.dt.minute / 60
    return np.where(dark(t), "weekend", np.where((ny.dt.dayofweek < 5) & (hour >= 9.5) & (hour < 16), "regular", "extended"))


def add_mid(df, S):
    """Issuer mid-quote for every primary trade: the attested price net of the median half-spread for its
    regime (before/after the switch) and session, so that a change in the mix of mints and redemptions does
    not move the measured quote."""
    hs = S.groupby(["post", "session"])["hs"].median()
    sess = session_of(df["time"])
    post = (df["time"] > ENGINE_START).values
    h = np.array([hs.get((p, s_), hs.get((p, "regular"), 0.0)) for p, s_ in zip(post, sess)])
    df = df.copy()
    df["mid"] = np.where(df["side"] == 0, df["price"] * np.exp(-h), df["price"] * np.exp(h))
    return df


def series_from(frame, col="price", wcol="usd"):
    out = {}
    for tk, x in frame.groupby("ticker"):
        x = x.set_index("time").sort_index()
        out[tk] = pd.DataFrame({"price": x[col], "w": x[wcol]})
    return out


def curves_for(P, cols, n_boot=1000):
    cs = [capture(P, c, n_boot=n_boot) for c in cols]
    return {k: np.array([c[k] for c in cs]) for k in ("k", "lo", "hi", "n")}


def curves_matched(Q, K, cols, kd="stock", n_boot=1000):
    """Capture of the issuer and of Kraken at each hour on the same token-weekends (inner join)."""
    out = {"Q": {k: [] for k in ("k", "lo", "hi", "n")}, "K": {k: [] for k in ("k", "lo", "hi", "n")}}
    J = Q[Q.kind == kd].merge(K, on=["ticker", "close_day"], suffixes=("_q", "_k")).rename(columns={"g_q": "g"})
    for c in cols:
        z = J.dropna(subset=[f"{c}_q", f"{c}_k"])
        for side in ("q", "k"):
            cc = capture(z.rename(columns={f"{c}_{side}": "x"}), "x", n_boot=n_boot)
            for k in ("k", "lo", "hi", "n"):
                out[side.upper()][k].append(cc[k])
    return {s_: {k: np.array(v) for k, v in d.items()} for s_, d in out.items()}


def tost(Q, K, lab, margin=0.15, n_boot=1000, kd="stock"):
    """Matched issuer-minus-Kraken capture with a 90% bootstrap interval: equivalent within +-margin if the
    whole interval lies inside it (two one-sided tests at 5%)."""
    if kd is not None:
        Q = Q[Q.kind == kd]
    J = Q.merge(K, on=["ticker", "close_day"], suffixes=("_q", "_k"))
    J = J.dropna(subset=[f"{lab}_q", f"{lab}_k"]).rename(columns={"g_q": "g"})
    if len(J) < 10:
        return dict(k=np.nan, lo90=np.nan, hi90=np.nan, n=len(J), eq=False, nw=0)
    J = J.assign(d=J[f"{lab}_q"] - J[f"{lab}_k"])
    k = np.cov(J.d, J.g)[0, 1] / np.var(J.g, ddof=1)
    rng = np.random.default_rng(0)
    groups = {d: g for d, g in J.groupby("close_day")}
    keys = list(groups)
    ks = []
    for _ in range(n_boot):
        z = pd.concat([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        ks.append(np.cov(z.d, z.g)[0, 1] / np.var(z.g, ddof=1))
    lo, hi = np.nanpercentile(ks, 5), np.nanpercentile(ks, 95)
    loo = [np.cov(J[J.close_day != d].d, J[J.close_day != d].g)[0, 1] / np.var(J[J.close_day != d].g, ddof=1) for d in keys]
    return dict(k=k, lo90=lo, hi90=hi, n=len(J), eq=(lo > -margin) and (hi < margin), nw=len(keys),
                loo_min=min(loo), loo_max=max(loo), margin_min=max(abs(lo), abs(hi)))


def venue_panel(sec, df_mid, how="median"):
    """Ondo on-chain venue prices around each ordinary weekend, relative to the issuer's mid in the hour
    before Friday's close (available before and after the switch)."""
    rows = []
    for tk, x in sec.groupby("ticker"):
        x = x.set_index("time").sort_index()
        q = df_mid[df_mid.ticker == tk].set_index("time").sort_index()
        cl = closures(stock_daily(tk))
        cl = cl[((cl.open_day - cl.close_day).dt.days == 3) & (cl.t_close > x.index[0]) & (cl.t_open < x.index[-1])]
        for _, c in cl.iterrows():
            b = window(q, c.t_close, "1h")
            if b.empty:
                continue
            B = b["mid"].median()
            o0 = pd.Timestamp(c.open_day.year, c.open_day.month, c.open_day.day, tz=NY)
            r = {"ticker": tk, "kind": kind(tk), "close_day": c.close_day, "post": is_post(c.t_close),
                 "g": np.log(c.p_open / c.p_close)}
            for d, h in GRID:
                ts = (o0 + pd.Timedelta(days=DAY[d], hours=h)).tz_convert("UTC")
                w = window(x, ts, "4h")
                r[f"{d} {h:02d}"] = np.log(agg_price(w, how) / B) if len(w) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


DARK_COLS = ["Sat 06", "Sat 12", "Sat 18", "Sun 06", "Sun 12", "Sun 16"]   # four-hour windows that do not overlap


def dark_noise(V, n_boot=1000):
    """Dispersion of venue prices in the dark window that is unrelated to the weekend gap: the standard
    deviation of the residual from regressing the price on the gap, pooled over dark-window hours."""
    z = V.melt(id_vars=["ticker", "close_day", "g"], value_vars=DARK_COLS).dropna()
    if len(z) < 20:
        return dict(sd=np.nan, lo=np.nan, hi=np.nan, n=len(z))
    def sd(q):
        b = np.cov(q.value, q.g)[0, 1] / np.var(q.g, ddof=1)
        return float(np.std(q.value - b * q.g, ddof=1)) * 1e4
    lo, hi = boot_ci({d: g for d, g in z.groupby("close_day")}, sd, n_boot)
    return dict(sd=sd(z), lo=lo, hi=hi, n=len(z))


def did_activity(sec, kr):
    """Token-week difference-in-differences of the dark-window share of trades (count and value), Ondo venues
    against Kraken xStocks, February to October 2026, with token and week fixed effects and standard errors
    clustered by week; event-time coefficients by four-week bins relative to the switch."""
    import statsmodels.formula.api as smf
    rows = []
    for venue, t, tk, w, usd in (("ondo", sec["time"], sec["ticker"], sec["w"], sec["usd"] * sec["w"]),
                                 ("kraken", pd.Series(kr.index), kr["ticker"].values, None, kr["usd"].values)):
        t = pd.Series(t).reset_index(drop=True)
        f = pd.DataFrame({"t": t, "tk": np.asarray(tk), "w": 1.0 if w is None else np.asarray(w),
                          "usd": np.asarray(usd)})
        f = f[(f.t >= ACT_START)]
        f["dk"] = dark(f.t)
        f["week"] = f.t.dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time
        f["wd"] = f.w * f.dk
        f["ud"] = f.usd * f.dk
        g = f.groupby(["tk", "week"])[["w", "wd", "usd", "ud"]].sum().reset_index()
        g["share_n"] = g.wd / g.w
        g["share_usd"] = g.ud / g.usd
        g["n"] = g.w
        g["venue"] = venue
        rows.append(g)
    P = pd.concat(rows)
    P = P[P.week < P.week.max()]
    P["unit"] = P.venue + "_" + P.tk
    P["treat"] = (P.venue == "ondo").astype(int)
    P["post"] = (P.week >= SWITCH.tz_localize(None).normalize()).astype(int)
    P["tp"] = P.treat * P.post
    out = {}
    for y in ("share_n", "share_usd"):
        m = smf.wls(f"{y} ~ tp + C(unit) + C(week)", data=P, weights=np.sqrt(P.n)).fit(
            cov_type="cluster", cov_kwds={"groups": P.week.astype(str)})
        out[y] = (m.params["tp"], m.bse["tp"], m.pvalues["tp"])
    # event time: four-week bins, reference bin is the last before the switch
    sw = SWITCH.tz_localize(None).normalize()
    P["rel"] = ((P.week - sw).dt.days // 28).clip(-4, 3)
    ev = {}
    for r in sorted(P.rel.unique()):
        if r == -1:
            continue
        P[f"e{r + 10}"] = ((P.rel == r) & (P.treat == 1)).astype(int)
    terms = " + ".join(f"e{r + 10}" for r in sorted(P.rel.unique()) if r != -1)
    m = smf.wls(f"share_n ~ {terms} + C(unit) + C(week)", data=P, weights=np.sqrt(P.n)).fit(
        cov_type="cluster", cov_kwds={"groups": P.week.astype(str)})
    for r in sorted(P.rel.unique()):
        if r != -1:
            ev[int(r)] = (m.params[f"e{r + 10}"], m.bse[f"e{r + 10}"])
    return out, ev, P


def option_value(df_mid, kr_series, S):
    """Wild-card value of the issuer's dark-window quote: for each dark-window primary trade in a token
    Kraken lists, the gain a trader would make by trading at the attested price in the direction of
    Kraken's price (normalized by the Kraken/issuer ratio in the hour before Friday's close), marked at
    Monday's open; and whether actual trades go in that direction when Kraken deviates by more than the
    half-spread."""
    rows = []
    post = df_mid[(df_mid.time > SWITCH) & dark(df_mid.time)]
    for tk, x in post.groupby("ticker"):
        if tk not in kr_series:
            continue
        k = kr_series[tk]["price"]
        q_all = df_mid[df_mid.ticker == tk].set_index("time").sort_index()
        cl = closures(stock_daily(tk))
        for _, c in cl[is_post(cl.t_close)].iterrows():
            w = x[(x.time > c.t_close) & (x.time < c.t_open)]
            if w.empty:
                continue
            bq = window(q_all, c.t_close, "1h")["mid"].median()
            bk = k[(k.index > c.t_close - pd.Timedelta("1h")) & (k.index <= c.t_close)].median()
            if not (np.isfinite(bq) and np.isfinite(bk)):
                continue
            for _, tr in w.iterrows():
                kk = k[(k.index > tr.time - pd.Timedelta("5min")) & (k.index <= tr.time)]
                if kk.empty:
                    continue
                dev = np.log(kk.iloc[-1] / bk) - np.log(tr.mid / bq)      # Kraken move minus issuer move
                hs = abs(np.log(tr.price / tr.mid))
                sgn = 1 if tr.side == 0 else -1
                rows.append({"ticker": tk, "close_day": c.close_day, "dev": dev, "hs": hs, "sgn": sgn,
                             "usd": tr.usd, "mon_mid": np.log(bq * c.p_open / c.p_close / tr.mid)})
    return pd.DataFrame(rows)


def idio_gaps(P):
    """Replace each stock's weekend gap and checkpoint moves by their idiosyncratic part: minus the stock's
    beta (daily returns on SPY, sample period) times SPY's gap or move on the same weekend."""
    spy = stock_daily("SPY")
    rs = np.log(spy.close).diff()
    beta = {}
    for tk in P.ticker.unique():
        try:
            r = np.log(stock_daily(tk).close).diff()
            z = pd.concat([r, rs], axis=1, keys=["r", "m"]).dropna().iloc[-500:]
            beta[tk] = np.cov(z.r, z.m)[0, 1] / np.var(z.m, ddof=1)
        except Exception:  # noqa: BLE001
            beta[tk] = np.nan
    cl = closures(spy).set_index("close_day")
    gspy = np.log(cl.p_open / cl.p_close)
    P = P.copy()
    b = P.ticker.map(beta)
    gm = P.close_day.map(gspy)
    P["g"] = P["g"] - b * gm
    # checkpoint moves: subtract beta times SPY-token capture is unavailable at all hours, so we remove the
    # market part with the same beta applied to the market gap scaled by the stock's own capture slope
    return P.dropna(subset=["g"])


def leadlag(df_mid, krs, freq="5min", lags=3, refresh=False):
    """Dark-window lead-lag between the issuer's mid and Kraken's last trade, pooled over tokens: log changes
    in freq bins (carried forward at most three bins), each series regressed on the other's current and
    lagged changes and on its own lags; errors clustered by token-weekend."""
    import statsmodels.formula.api as smf
    post = df_mid[(df_mid.time > SWITCH) & dark(df_mid.time)]
    frames = []
    for tk, kx in krs.items():
        q = post[post.ticker == tk].set_index("time")["mid"].sort_index()
        if len(q) < 100:
            continue
        k = kx.loc[(kx.index > SWITCH), "price"]
        idx = pd.date_range(SWITCH.ceil(freq), q.index.max().floor(freq), freq=freq)
        idx = idx[dark(idx)]
        qq = np.log(q.resample(freq).last().reindex(idx))
        kk = np.log(k.resample(freq).last().reindex(idx))
        if not refresh:
            qq, kk = qq.ffill(limit=3), kk.ffill(limit=3)
        wk = weekend_week(pd.Series(idx, index=idx))
        step = pd.Series(idx, index=idx).diff() == pd.Timedelta(freq)     # adjacent bins only
        # changes within one dark window over one bin; with refresh=True both series must trade in both bins
        dq = qq.diff().where(step & (wk == wk.shift()))
        dk = kk.diff().where(step & (wk == wk.shift()))
        d = pd.DataFrame({"dq": dq, "dk": dk}, index=idx)
        for L in range(1, lags + 1):
            d[f"dk{L}"] = d.dk.shift(L)
            d[f"dq{L}"] = d.dq.shift(L)
        d["cl"] = tk + "_" + wk.astype(str)
        frames.append(d)
    D = pd.concat(frames)
    D = D.dropna()
    D = D[(D.dq != 0) | (D.dk != 0)]
    kl = " + ".join(f"dk{L}" for L in range(1, lags + 1))
    ql = " + ".join(f"dq{L}" for L in range(1, lags + 1))
    m1 = smf.ols(f"dq ~ dk + {kl} + {ql}", data=D).fit(cov_type="cluster", cov_kwds={"groups": D.cl})
    m2 = smf.ols(f"dk ~ dq + {ql} + {kl}", data=D).fit(cov_type="cluster", cov_kwds={"groups": D.cl})
    def lagsum(m, v):
        names = [f"{v}{L}" for L in range(1, lags + 1)]
        b = m.params[names].sum()
        V = m.cov_params().loc[names, names].values.sum()
        return b, np.sqrt(V)
    return dict(n=len(D), q_on_k=lagsum(m1, "dk"), k_on_q=lagsum(m2, "dq"), q_on_k0=(m1.params["dk"], m1.bse["dk"]),
                k_on_q0=(m2.params["dq"], m2.bse["dq"]))


def noise_did(sec_clean, df_mid, krs, n_boot=1000):
    """Dark-window noise, one trade per window (the last), Ondo venues and Kraken on the same tokens and the
    same weekends from February 2026; difference-in-differences of noise bootstrapped over weekends."""
    V = venue_panel(sec_clean, df_mid, how="last")
    tks = set(sec_clean.ticker)
    K = hourly_panel({tk: x[["price"]] for tk, x in krs.items() if tk in tks}, "4h", 1, how="last")
    V = V[pd.to_datetime(V.close_day).dt.tz_localize("UTC") >= ACT_START]
    K = K[pd.to_datetime(K.close_day).dt.tz_localize("UTC") >= ACT_START]
    days = set(V.close_day) & set(K.close_day)   # the same weekends on both sides
    V, K = V[V.close_day.isin(days)], K[K.close_day.isin(days)]
    def long(P, venue):
        z = P.melt(id_vars=["ticker", "close_day", "g", "post"], value_vars=DARK_COLS).dropna()
        return z.assign(venue=venue)
    L = pd.concat([long(V, "ondo"), long(K, "kraken")])
    def sd(z):
        if len(z) < 10:
            return np.nan
        b = np.cov(z.value, z.g)[0, 1] / np.var(z.g, ddof=1)
        return float(np.std(z.value - b * z.g, ddof=1)) * 1e4
    def stat(z):
        o = sd(z[(z.venue == "ondo") & z.post]) - sd(z[(z.venue == "ondo") & ~z.post])
        k = sd(z[(z.venue == "kraken") & z.post]) - sd(z[(z.venue == "kraken") & ~z.post])
        return o - k
    out = {}
    for v in ("ondo", "kraken"):
        for pp in (False, True):
            z = L[(L.venue == v) & (L.post == pp)]
            out[(v, pp)] = (sd(z), len(z))
    lo, hi = boot_ci({d: g for d, g in L.groupby("close_day")}, stat, n_boot)
    return out, (stat(L), lo, hi), L.close_day.nunique()


def weekend_week(t):
    """Week index anchored at Friday 20:00 New York (local time, so daylight saving does not split a dark
    window): each week holds one complete dark window."""
    ny = t.dt.tz_convert(NY).dt.tz_localize(None)
    ref = pd.Timestamp("2026-01-30 20:00")
    return ((ny - ref).dt.total_seconds() // (7 * 86400)).astype(int)


def did_activity_v2(sec, kr_long, placebo=None):
    """Token-week difference-in-differences of the dark-window share of trades and of value, Ondo venues
    (without same-transaction issuer fills) against Kraken, February-October 2026, weeks anchored at
    Friday 20:00 New York; token and week fixed effects, unweighted, errors clustered by week; event-time
    coefficients in four-week bins with a joint pre-trend test."""
    import statsmodels.formula.api as smf
    sw = ENGINE_START if placebo is None else placebo
    sw_week = int(weekend_week(pd.Series([sw + pd.Timedelta("1s")])).iloc[0])
    rows = []
    for venue, t, tk, w, usd in (("ondo", sec["time"], sec["ticker"], sec["w"], sec["usd"] * sec["w"]),
                                 ("kraken", pd.Series(kr_long.index), kr_long["ticker"].values, None, kr_long["usd"].values)):
        f = pd.DataFrame({"t": pd.Series(t).reset_index(drop=True), "tk": np.asarray(tk),
                          "w": 1.0 if w is None else np.asarray(w), "usd": np.asarray(usd)})
        f = f[f.t >= ACT_START]
        f["dk"] = dark(f.t)
        f["week"] = weekend_week(f.t)
        f["wd"], f["ud"] = f.w * f.dk, f.usd * f.dk
        g = f.groupby(["tk", "week"])[["w", "wd", "usd", "ud"]].sum().reset_index()
        g["cnt"] = f.groupby(["tk", "week"]).size().values
        g["share_n"], g["share_usd"] = g.wd / g.w, g.ud / g.usd
        g["venue"] = venue
        rows.append(g)
    P = pd.concat(rows)
    P = P[(P.week < P.week.max()) & (P.cnt >= 5)]
    if placebo is not None:
        P = P[P.week < int(weekend_week(pd.Series([ENGINE_START + pd.Timedelta("1s")])).iloc[0])]
    P["unit"] = P.venue + "_" + P.tk
    P["treat"] = (P.venue == "ondo").astype(int)
    P["post"] = (P.week >= sw_week).astype(int)
    P["tp"] = P.treat * P.post
    out = {}
    for y in ("share_n", "share_usd"):
        m = smf.ols(f"{y} ~ tp + C(unit) + C(week)", data=P).fit(cov_type="cluster", cov_kwds={"groups": P.week})
        out[y] = (m.params["tp"], m.bse["tp"], m.pvalues["tp"])
    ev = {}
    if placebo is None:
        P["rel"] = ((P.week - sw_week) // 4).clip(-4, 3)
        names = []
        for r in sorted(P.rel.unique()):
            if r == -1:
                continue
            nm = f"e{int(r) + 10}"
            P[nm] = ((P.rel == r) & (P.treat == 1)).astype(int)
            names.append((int(r), nm))
        m = smf.ols("share_n ~ " + " + ".join(n for _, n in names) + " + C(unit) + C(week)", data=P).fit(
            cov_type="cluster", cov_kwds={"groups": P.week})
        for r, nm in names:
            ev[r] = (m.params[nm], m.bse[nm])
        pre = [nm for r, nm in names if r < -1]
        ev["pretest"] = float(m.f_test(", ".join(f"{n} = 0" for n in pre)).pvalue) if pre else np.nan
    return out, ev, P


def futures5():
    """Five-minute E-mini S&P 500 (ES) and Nasdaq-100 (NQ) futures, indexed at bar end (last 60 days)."""
    out = {}
    for f, k in (("ES=F", "ES"), ("NQ=F", "NQ")):
        j = json.loads((DATA / "stocks" / f"{f}_5m.json").read_text())["chart"]["result"][0]
        t = pd.to_datetime(j["timestamp"], unit="s", utc=True) + pd.Timedelta("5min")
        out[k] = pd.Series(j["indicators"]["quote"][0]["close"], index=t).dropna()
    return out


def futures_window5(df_mid, n_perm=5000, seed=0):
    """Unlevered index tokens between Sunday 18:00 and 20:00 New York, weekends covered by five-minute
    futures data: for each primary trade, the futures' move since Friday 16:00 against the issuer's mid
    move since Friday's close; the gain from trading at the quote in the futures' direction, net of the
    half-spread, marked at the issuer's own mid at 20:00-21:00 and at Monday's open. Inference: sign-flip
    randomization over weekends."""
    fut = futures5()
    rows = []
    x_all = df_mid[(df_mid.time > SWITCH) & df_mid.ticker.isin(FUT_MAP)]
    for tk, x in x_all.groupby("ticker"):
        f = fut[FUT_MAP[tk]]
        q = x.set_index("time").sort_index()
        cl = closures(stock_daily(tk))
        cl = cl[is_post(cl.t_close) & ((cl.open_day - cl.close_day).dt.days == 3) & (cl.t_close > f.index[0])]
        for _, c in cl.iterrows():
            o0 = pd.Timestamp(c.open_day.year, c.open_day.month, c.open_day.day, tz=NY)
            a, b = (o0 - pd.Timedelta("6h")).tz_convert("UTC"), (o0 - pd.Timedelta("4h")).tz_convert("UTC")
            w = q[(q.index > a) & (q.index <= b)]
            bq = window(q, c.t_close, "1h")["mid"].median()
            later = q[(q.index > b) & (q.index <= b + pd.Timedelta("1h"))]["mid"]
            fb = f[f.index <= c.t_close]
            if w.empty or not np.isfinite(bq) or fb.empty:
                continue
            m_later = later.median() if len(later) else np.nan
            for t, tr in w.iterrows():
                ff = f[(f.index <= t) & (f.index > t - pd.Timedelta("15min"))]
                if ff.empty:
                    continue
                dev = np.log(ff.iloc[-1] / fb.iloc[-1]) - np.log(tr.mid / bq)
                hs = abs(np.log(tr.price / tr.mid))
                sd = np.sign(dev)
                rows.append({"ticker": tk, "close_day": c.close_day, "dev": dev, "hs": hs, "usd": tr.usd,
                             "sgn": 1 if tr.side == 0 else -1, "hour": t.tz_convert(NY).hour,
                             "g_later": sd * np.log(m_later / tr.mid) - hs if np.isfinite(m_later) else np.nan,
                             "g_open": sd * np.log(bq * c.p_open / c.p_close / tr.mid) - hs})
    F = pd.DataFrame(rows)
    if F.empty:
        return F, {}
    out = {}
    fo = F[abs(F.dev) > F.hs]
    for col in ("g_later", "g_open"):
        z = fo.dropna(subset=[col])
        wk = z.groupby("close_day").apply(lambda q: np.average(q[col], weights=q.usd)) * 1e4
        rng = np.random.default_rng(seed)
        obs = wk.mean()
        perm = [(wk * rng.choice([-1, 1], len(wk))).mean() for _ in range(n_perm)]
        out[col] = dict(mean=float(np.average(z[col], weights=z.usd) * 1e4), wk_mean=float(obs),
                        wk_pos=int((wk > 0).sum()), n_wk=int(len(wk)),
                        p=float(np.mean(np.abs(perm) >= abs(obs))))
    out["n"], out["n_out"], out["n_wk"] = len(F), len(fo), F.close_day.nunique()
    out["right"] = float((np.sign(fo.dev) == fo.sgn).mean()) if len(fo) else np.nan
    out["tickers"] = sorted(F.ticker.unique())
    return F, out





def fig_crossed(J, path, A=None):
    """(a) Crossed primary trades after the switch by hour of the week (New York); (b) crossing rate per
    opportunity (trades with a valid opposite attestation) by month and lag, whole sample, largest episode
    excluded."""
    import matplotlib.pyplot as plt
    import palette as Pl
    Pl.setup()
    # two separate files (fig_crossed_a, fig_crossed_b); subcaptions are set in LaTeX
    path = Path(path)
    fig, ax = plt.subplots(figsize=(Pl.COL_W, 1.35))
    jp = J[J.post] if "post" in J else J
    c = jp.groupby("how").cross.sum().reindex(range(168), fill_value=0)
    ax.axvspan(4 * 24 + 20, 6 * 24 + 20, color=Pl.GREY, alpha=0.12, lw=0)
    ax.bar(c.index, c.values, width=1.0, color=Pl.RED)
    ax.set_xticks([d * 24 for d in range(8)])
    ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", ""])
    ax.set_xlim(0, 168)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylabel("Crossed trades")
    fig.savefig(path.with_name("fig_crossed_a.pdf"))
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(Pl.COL_W, 1.35))
    if A is not None:
        for (lo, hi), col, lab in (((-1, 2), Pl.SKY, "signed 0-2 s apart"), ((10, 32), Pl.RED, "10-30 s apart")):
            z = A[(A.lag > lo) & (A.lag <= hi)]
            r = z.groupby("month").cross.mean() * 100
            n = z.groupby("month").size()
            r = r[n >= 200]
            ax.plot(pd.to_datetime(r.index), r.values, color=col, marker="o", ms=2, lw=0.9, label=lab)
        ax.axvline(ENGINE_START.tz_localize(None), color=Pl.INK, lw=0.6, ls="--")
        ax.set_ylabel("Crossed (% of trades)")
        ax.legend(loc="upper left")
        import matplotlib.dates as mdates
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    fig.savefig(path.with_name("fig_crossed_b.pdf"))
    plt.close(fig)


def quote_delay(df_mid, lags=(0, 5, 15, 30, 60)):
    """Delay of the issuer's quote behind index futures on Sunday evening: for primary trades in unlevered
    index tokens between 18:15 and 22:00 New York, the issuer's mid move since Friday's close regressed on
    the futures' move since Friday at lag L minutes before the trade, one regression per L. The lag with the
    best fit bounds the quote delay delta. Errors clustered by weekend."""
    import statsmodels.formula.api as smf
    fut = futures5()
    rows = []
    for tk, x in df_mid[(df_mid.time > SWITCH) & df_mid.ticker.isin(FUT_MAP)].groupby("ticker"):
        f = fut[FUT_MAP[tk]]
        q = x.set_index("time").sort_index()
        cl = closures(stock_daily(tk))
        cl = cl[is_post(cl.t_close) & ((cl.open_day - cl.close_day).dt.days == 3) & (cl.t_close > f.index[0])]
        for _, c in cl.iterrows():
            o0 = pd.Timestamp(c.open_day.year, c.open_day.month, c.open_day.day, tz=NY)
            a, b = (o0 - pd.Timedelta("5h45min")).tz_convert("UTC"), (o0 - pd.Timedelta("4h")).tz_convert("UTC")
            w = q[(q.index > a) & (q.index <= b)]
            bq = window(q, c.t_close, "1h")["mid"].median()
            fb = f[f.index <= c.t_close]
            if w.empty or not np.isfinite(bq) or fb.empty:
                continue
            for t, tr in w.iterrows():
                r = {"close_day": c.close_day, "tk": tk, "t": t, "y": np.log(tr.mid / bq)}
                for L in lags:
                    ff = f[f.index <= t - pd.Timedelta(minutes=L)]
                    r[f"x{L}"] = np.log(ff.iloc[-1] / fb.iloc[-1]) if len(ff) and ff.index[-1] > t - pd.Timedelta(minutes=L + 15) else np.nan
                rows.append(r)
    D = pd.DataFrame(rows)
    out = {"n": len(D.dropna(subset=["y", "x0"])), "n_wk": D.close_day.nunique() if len(D) else 0}
    if len(D):
        out["top2"] = D.groupby("close_day").size().sort_values(ascending=False).iloc[:2].sum() / len(D)
    for L in lags:
        z = D.dropna(subset=["y", f"x{L}"]).sort_values(["tk", "close_day", "t"])
        # changes between consecutive trades of the same token on the same Sunday: within-weekend variation
        z = z.assign(dy=z.groupby(["tk", "close_day"]).y.diff(), dx=z.groupby(["tk", "close_day"])[f"x{L}"].diff()).dropna()
        z = z[z.dx != 0]
        if len(z) < 20:
            continue
        m = smf.ols("dy ~ dx", data=z).fit(cov_type="cluster", cov_kwds={"groups": z.close_day.astype(str)})
        out[L] = (m.params["dx"], m.bse["dx"], m.rsquared, len(z))
    return out


def fe_ols(D, y, xs, fe=("tk", "d"), cluster="d", iters=8):
    """OLS of y on xs with fixed effects absorbed by alternating demeaning; errors clustered."""
    import statsmodels.api as sm
    Z = D[list(dict.fromkeys([y] + list(xs) + list(fe) + [cluster]))].copy()
    cols = [y] + list(xs)
    for _ in range(iters):
        for f in fe:
            Z[cols] = Z[cols] - Z.groupby(f)[cols].transform("mean")
    m = sm.OLS(Z[y], Z[list(xs)]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(D[cluster])[0]})
    return m


def ttl_by_chain(df):
    """Attestation lifetime per chain: the upper envelope of expiration minus execution time (32 s on
    Ethereum, 15 s on BNB Chain)."""
    return (df.expiration - df.ts).groupby(df.chain).max().to_dict()

OPENINGS = [  # (days of week, hour, minute) New York: reference markets that open, fixed from Section 3
    ((6,), 18, 0), ((6,), 20, 0),                     # Sunday: futures, overnight session
    ((0, 1, 2, 3), 18, 0), ((0, 1, 2, 3), 20, 0),     # weekday futures reopen, overnight session
    ((0, 1, 2, 3, 4), 4, 0), ((0, 1, 2, 3, 4), 9, 30)]  # pre-market, exchange
PLACEBOS = [((0, 1, 2, 3, 4), 13, 0), ((0, 1, 2, 3, 4), 1, 0), ((5,), 12, 0)]


def near(t, events, width=60):
    ny = t.dt.tz_convert(NY)
    mins = ny.dt.hour * 60 + ny.dt.minute
    dow = ny.dt.dayofweek
    m = pd.Series(False, index=t.index)
    for days, h, mi in events:
        m |= dow.isin(days) & (mins >= h * 60 + mi) & (mins < h * 60 + mi + width)
    return m


def crossed_trades(df, thresh_bp=5, max_age="30s", start=None):
    """Trade-level crossed quotes after the switch: each primary trade is compared with the most recent
    attestation on the opposite side for the same token signed at most max_age earlier (signing time =
    expiration - TTL). A mint is crossed if its price is below that redemption price by more than thresh_bp;
    a redemption if its price is above that mint price. Every trade is a unit, so the sample does not
    condition on the outcome."""
    x = df[df.time > (SWITCH if start is None else start)].copy()
    ttl = ttl_by_chain(df)
    x["signed"] = pd.to_datetime(x.expiration - x.chain.map(ttl), unit="s", utc=True)
    x["expires"] = pd.to_datetime(x.expiration, unit="s", utc=True)
    out = []
    for a, z in x.groupby("asset"):
        z = z.sort_values("signed")
        for side, opp in ((0, 1), (1, 0)):
            me = z[z.side == side]
            ot = z[z.side == opp][["signed", "expires", "price", "user_id", "usd"]].rename(
                columns={"signed": "o_signed", "expires": "o_expires", "price": "o_price", "user_id": "o_user",
                         "usd": "o_usd"})
            if me.empty or ot.empty:
                continue
            j = pd.merge_asof(me, ot, left_on="signed", right_on="o_signed", direction="backward",
                              tolerance=pd.Timedelta(max_age))
            out.append(j)
    T = pd.concat(out, ignore_index=True)
    T["has_opp"] = T.o_price.notna()
    T.loc[T.has_opp, "has_opp"] = True
    gap = np.where(T.side == 0, np.log(T.o_price / T.price), np.log(T.price / T.o_price)) * 1e4
    T["gap"] = gap
    # both quotes valid at the same moment: the opposite attestation had not expired when this one was signed
    T["overlap"] = T.has_opp & (T.o_expires >= T.signed)
    T["same_user"] = T.has_opp & (T.user_id == T.o_user)
    T["cross"] = T.overlap & (T.gap > thresh_bp)
    T["open"] = near(T.time, OPENINGS)
    T["placebo"] = near(T.time, PLACEBOS)
    ny = T.time.dt.tz_convert(NY)
    T["day"] = ny.dt.date
    T["how"] = ny.dt.dayofweek * 24 + ny.dt.hour
    T["lag"] = (T.signed - T.o_signed).dt.total_seconds()
    T["post"] = T.time > ENGINE_START
    T["month"] = ny.dt.strftime("%Y-%m")
    return T


def episodes(T, gap_min=30):
    """Episodes: runs of crossed trades of any token separated by less than gap_min minutes."""
    c = T[T.cross].sort_values("time")
    if c.empty:
        return pd.DataFrame()
    eid = (c.time.diff() > pd.Timedelta(minutes=gap_min)).cumsum()
    g = c.groupby(eid)
    E = pd.DataFrame({"start": g.time.min(), "end": g.time.max(), "trades": g.size(), "usd": g.usd.sum(),
                      "tokens": g.asset.nunique(), "gap": g.gap.median(), "open_share": g.open.mean()})
    return E.sort_values("trades", ascending=False)


def user_pnl(df, start, end):
    """Realized P&L of each user over a window: matched minted and redeemed quantity per token valued at the
    user's own volume-weighted prices."""
    x = df[(df.time >= start) & (df.time <= end)]
    rows = []
    for (u, a), z in x.groupby(["user_id", "asset"]):
        m, r = z[z.side == 0], z[z.side == 1]
        if m.empty or r.empty:
            continue
        q = min(m.quantity.sum(), r.quantity.sum())
        pm = (m.price * m.quantity).sum() / m.quantity.sum()
        pr = (r.price * r.quantity).sum() / r.quantity.sum()
        rows.append({"user": u, "asset": a, "q_usd": q * pm, "pnl": q * (pr - pm)})
    return pd.DataFrame(rows)


def futures_window(df_mid, fut, S):
    """Index tokens between Sunday 18:00 (futures open) and 20:00 (issuer can hedge): for each primary trade,
    the futures move since Friday's close against the issuer's mid move; the gain from trading at the quote
    in the futures' direction, net of the half-spread, marked at Monday's open; and the direction of
    actual trades."""
    rows = []
    for tk, x in df_mid[(df_mid.time > SWITCH) & df_mid.ticker.isin(INDEX_ETF)].groupby("ticker"):
        f = fut["QQQ" if tk in ("QQQ", "TQQQ", "SQQQ") else "SPY"]["price"]
        q_all = x.set_index("time").sort_index()
        cl = closures(stock_daily(tk))
        cl = cl[is_post(cl.t_close) & ((cl.open_day - cl.close_day).dt.days == 3)]
        for _, c in cl.iterrows():
            o0 = pd.Timestamp(c.open_day.year, c.open_day.month, c.open_day.day, tz=NY)
            a, b = (o0 - pd.Timedelta("6h")).tz_convert("UTC"), (o0 - pd.Timedelta("4h")).tz_convert("UTC")
            w = q_all[(q_all.index > a) & (q_all.index <= b)]
            bq = window(q_all, c.t_close, "1h")["mid"].median()
            fb = f[f.index <= c.t_close]
            if w.empty or not np.isfinite(bq) or fb.empty:
                continue
            for t, tr in w.iterrows():
                ff = f[(f.index <= t) & (f.index > t - pd.Timedelta("1h"))]
                if ff.empty:
                    continue
                dev = np.log(ff.iloc[-1] / fb.iloc[-1]) - np.log(tr.mid / bq)
                hs = abs(np.log(tr.price / tr.mid))
                gain = np.sign(dev) * np.log(bq * c.p_open / c.p_close / tr.mid) - hs
                rows.append({"ticker": tk, "close_day": c.close_day, "dev": dev, "hs": hs, "gain": gain,
                             "sgn": 1 if tr.side == 0 else -1, "usd": tr.usd})
    return pd.DataFrame(rows)


def markout(df_mid, P):
    """Issuer's markout on dark-window primary trades after the switch: for each trade, the issuer's gain
    per dollar when the position is valued at Monday's open in token units (B times the weekend gap)."""
    rows = []
    P = P[P.post]
    for tk, x in df_mid[(df_mid.time > SWITCH) & dark(df_mid.time)].groupby("ticker"):
        p = P[P.ticker == tk]
        for _, c in p.iterrows():
            w = x[(x.time > c.t_close) & (x.time < c.t_close + pd.Timedelta("66h"))]
            if w.empty:
                continue
            sgn = np.where(w.side == 0, 1.0, -1.0)
            val = c.B * np.exp(c.g)
            rows.append(pd.DataFrame({"ticker": tk, "close_day": c.close_day, "usd": w.usd.values,
                                      "issuer": (-sgn * (val / w.price.values - 1)) * 1e4,
                                      "hour": w.time.dt.tz_convert(NY).dt.hour.values}))
    return pd.concat(rows) if rows else pd.DataFrame()


VENUES = {"0x9008d19f58aabd9ed0d60971565aa8510560ab41": "CoW Protocol",
          "0xf81377c3f03996fde219c90ed87a54c23dc480b3": "Ondo resolver",
          "0x00000688768803bbd44095770895ad27ad6b0d95": "Filler contract",
          "0x00000011f84b9aa48e5f8aa8b9897600006289be": "UniswapX",
          "0x000000000004444c5dc75cb358380d2e3de08a90": "Uniswap v4"}


def main():
    import statsmodels.formula.api as smf
    RES.mkdir(exist_ok=True)
    df = primary()
    if "chain" not in df:
        df["chain"] = "eth"
    S = half_spreads(df, "1min")
    df = add_mid(df, S)
    post = df[df.time > SWITCH]
    macro("stkNPrimary", f"{len(df):,}")
    macro("stkPrimaryUSD", f"\\${df.usd.sum() / 1e9:.2f}~billion")
    macro("stkNAssets", f"{df.ticker.nunique()}")
    macro("stkStart", df.time.min().strftime("%-d %B %Y"))
    macro("stkEnd", df.time.max().strftime("%-d %B %Y"))
    for ch in ("eth", "bsc"):
        z = df[df.chain == ch]
        cn = ch.capitalize()
        macro(f"stkN{cn}", f"{len(z):,}")
        macro(f"stkUSD{cn}", f"{z.usd.sum() / 1e9:.2f}")
        if len(z):
            macro(f"stkStart{cn}", z.time.min().strftime("%-d %B %Y"))
            zd = z[dark(z.time) & (z.time > SWITCH)]
            macro(f"stkPostWkTrades{cn}", f"{len(zd):,}")
            macro(f"stkPostWkUSD{cn}", f"{zd.usd.sum() / 1e6:.0f}")
            macro(f"stkFirstDark{cn}", zd.time.min().tz_convert(NY).strftime("%-d %B %H:%M") if len(zd) else "n/a")
            e = z.execution_id.sort_values()
            macro(f"stkIdGap{cn}", f"{int((e.max() - e.min() + 1) - e.nunique()):,}")
    pre_wk = df[(df.time <= SWITCH) & dark(df.time)]
    macro("stkPreWkTrades", f"{len(pre_wk)}")
    pw = post[dark(post.time)]
    macro("stkPostWkTrades", f"{len(pw):,}")
    macro("stkPostWkUSD", f"\\${pw.usd.sum() / 1e6:.0f}~million")
    macro("stkPostWkShare", f"{len(pw) / len(post) * 100:.0f}")
    macro("stkPostWkUsers", f"{pw.user_id.nunique()}")
    macro("stkPostUsers", f"{post.user_id.nunique()}")
    macro("stkPostWkMedUSD", f"{pw.usd.median():.0f}")
    u = pw.groupby("user_id").usd.sum().sort_values(ascending=False)
    macro("stkPostWkTopFive", f"{u.iloc[:5].sum() / u.sum() * 100:.0f}")

    # ---- spreads, matching windows, and whether the dark-window spread is a schedule
    S["day"] = S["time"].dt.tz_convert(NY).dt.date
    for pp, tag in ((False, "Pre"), (True, "Post")):
        for sess, sl in (("regular", "Reg"), ("extended", "Ext"), ("weekend", "Wk")):
            z = S[(S.post == pp) & (S.session == sess) & (S.day != pd.Timestamp("2026-07-12").date())]   # as Table tab:spread
            if len(z) < 20:
                continue
            lo, hi = boot_ci({d: g for d, g in z.groupby("day")}, lambda q: q.hs.median() * 1e4, 500)
            macro(f"stkHS{sl}{tag}", fmt(z.hs.median() * 1e4, 1))
            macro(f"stkHS{sl}{tag}Lo", fmt(lo, 1))
            macro(f"stkHS{sl}{tag}Hi", fmt(hi, 1))
            macro(f"stkHS{sl}{tag}N", f"{len(z):,}")
    for tol, tag in (("1min", "One"), ("10min", "Ten")):
        S2 = half_spreads(df, tol)
        for sess, sl in (("regular", "Reg"), ("weekend", "Wk")):
            z = S2[S2.post & (S2.session == sess)]
            macro(f"stkHS{sl}Post{tag}", fmt(z.hs.median() * 1e4, 1))
    fig_spread_week(half_spreads(df, "1min"), RES / "fig_spread_week.pdf")
    # dark-window spread across tokens vs each token's weekend-gap volatility
    tk_of = df.drop_duplicates("asset").set_index("asset")["ticker"]
    pairs = []
    for a, x in df[df.time > SWITCH].groupby("asset"):
        m_ = x[x.side == 0].sort_values("time")
        r_ = x[x.side == 1].sort_values("time")
        if m_.empty or r_.empty:
            continue
        j = pd.merge_asof(m_[["time", "price"]], r_[["time", "price"]].rename(columns={"price": "rp", "time": "rt"}),
                          left_on="time", right_on="rt", direction="nearest", tolerance=pd.Timedelta("1min")).dropna()
        j = j[dark(j["time"])]
        if len(j) >= 5:
            pairs.append((tk_of.get(a), float(np.median(np.log(j.price / j.rp) / 2)) * 1e4, len(j)))
    T = pd.DataFrame(pairs, columns=["ticker", "hs", "n"]).dropna()
    vol = {}
    for tk in T.ticker:
        try:
            cl = closures(stock_daily(tk))
            g = np.log(cl.p_open / cl.p_close)
            vol[tk] = float(g.std()) * 1e4
        except Exception:  # noqa: BLE001
            pass
    T["vol"] = T.ticker.map(vol)
    T = T.dropna()
    macro("hsTkN", f"{len(T)}")
    macro("hsTkPTen", fmt(T.hs.quantile(0.1), 1))
    macro("hsTkPNinety", fmt(T.hs.quantile(0.9), 1))
    macro("hsTkVolCorr", fmt(np.corrcoef(T.hs, T.vol)[0, 1]))
    mreg = smf.ols("hs ~ vol", data=T).fit(cov_type="HC1")
    macro("hsTkSlope", fmt(mreg.params["vol"] * 100, 2))      # bp of half-spread per 100 bp of gap s.d.
    macro("hsTkSlopeSE", fmt(mreg.bse["vol"] * 100, 2))
    macro("hsTkVolPTen", fmt(T.vol.quantile(0.1), 0))
    macro("hsTkVolPNinety", fmt(T.vol.quantile(0.9), 0))

    # ---- capture curves on a matched sample: the stocks and ETFs Kraken lists, post-switch weekends
    krs = kraken()
    kr_tk = set(krs)
    Q = hourly_panel(series_from(post[post.ticker.isin(kr_tk)], "mid"), "2h")
    Qall = hourly_panel(series_from(post, "mid"), "2h")
    K_all = hourly_panel({tk: x[["price"]] for tk, x in krs.items()}, "2h", 3)
    K = K_all[K_all.post]
    Kpre = K_all[(~K_all.post) & (K_all.t_close >= ACT_START)]
    F = hourly_panel(futures(), "1h")
    F["kind"] = "index"
    F = F[F.post]
    cols = [f"{d} {h:02d}" for d, h in GRID]
    curves = {}
    for name, Pn in (("Issuer quote (Ondo)", Q), ("Venue price (Kraken xStocks)", K), ("Index futures", F),
                     ("Issuer quote, all tokens", Qall)):
        for kd in ("index", "stock"):
            z = Pn[Pn.kind == kd]
            if not z.empty:
                curves[(name, kd)] = curves_for(z, cols)
    fig_capture(curves, RES / "fig_capture.pdf")
    for kd in ("stock", "index"):
        cm = curves_matched(Q, K, cols, kd)
        curves[("Issuer quote (Ondo)", kd)] = cm["Q"]
        curves[("Venue price (Kraken xStocks)", kd)] = cm["K"]
    fig_hook(curves, RES / "fig_hook.pdf")
    key = {"Sun 12": "SunTwelve", "Sun 17": "SunSeventeen", "Sun 19": "SunNineteen", "Sun 20": "SunTwenty", "Sun 22": "SunTwentytwo",
           "Mon 03": "MonThree", "Mon 09": "MonNine"}
    # issuer and Kraken macros are on matched token-weekends
    tags = {"Issuer quote (Ondo)": "Iss", "Venue price (Kraken xStocks)": "Kr", "Index futures": "Fut",
            "Issuer quote, all tokens": "IssAll"}
    for (name, kd), c in curves.items():
        for lab, mac in key.items():
            i = cols.index(lab)
            pre = f"cap{tags[name]}{kd.capitalize()}{mac}"
            macro(pre, fmt(c["k"][i]))
            macro(pre + "Lo", fmt(c["lo"][i]))
            macro(pre + "Hi", fmt(c["hi"][i]))
            macro(pre + "N", f"{int(c['n'][i])}")
    macro("capNWeekendsPost", f"{Q.close_day.nunique()}")
    macro("capNMatchTickers", f"{Q.ticker.nunique()}")
    macro("capNIssTickers", f"{Qall.ticker.nunique()}")
    for lab, mac in (("Sun 17", "SunSeventeen"), ("Sun 20", "SunTwenty"), ("Sun 22", "SunTwentytwo"), ("Mon 03", "MonThree"), ("Mon 09", "MonNine")):
        t = tost(Q, K, lab)
        macro(f"capDiff{mac}", fmt(t["k"]))
        macro(f"capDiff{mac}Lo", fmt(t["lo90"]))
        macro(f"capDiff{mac}Hi", fmt(t["hi90"]))
        macro(f"capDiff{mac}N", f"{t['n']}")
        macro(f"capDiff{mac}NW", f"{t['nw']}")
        macro(f"capDiff{mac}Eq", "yes" if t["eq"] else "no")
        macro(f"capDiff{mac}LooMin", fmt(t.get("loo_min", np.nan)))
        macro(f"capDiff{mac}LooMax", fmt(t.get("loo_max", np.nan)))
        macro(f"capDiff{mac}Margin", fmt(t.get("margin_min", np.nan)))
    # Kraken's own pre-switch weekends as a placebo for the level
    for lab, mac in (("Sun 17", "SunSeventeen"), ("Mon 03", "MonThree")):
        c = capture(Kpre[Kpre.kind == "stock"], lab, n_boot=1000)
        macro(f"capKrPre{mac}", fmt(c["k"]))
        macro(f"capKrPre{mac}Lo", fmt(c["lo"]))
        macro(f"capKrPre{mac}Hi", fmt(c["hi"]))

    # ---- H1: dark-window noise of Ondo venues vs Kraken, same weekends from February 2026, one trade per window
    sec = secondary_ondo()
    sec_clean = sec[~sec.primary_in_tx & ~sec.weth_in_tx]
    nd, (dd, dlo, dhi), nwk = noise_did(sec_clean, df, krs)
    for (v, pp), (sdv, n) in nd.items():
        tag = ("Ven" if v == "ondo" else "Kr") + ("Post" if pp else "Pre")
        macro(f"noise{tag}", fmt(sdv, 0))
        macro(f"noise{tag}N", f"{n}")
    macro("noiseDiD", fmt(dd, 0))
    macro("noiseDiDLo", fmt(dlo, 0))
    macro("noiseDiDHi", fmt(dhi, 0))
    macro("noiseNWeekends", f"{nwk}")
    macro("stkVenClean", f"{len(sec_clean):,}")

    # ---- does the issuer follow Kraken? dark-window lead-lag at five minutes
    ll = leadlag(df, krs)
    macro("llN", f"{ll['n']:,}")
    for fq, tg in (("5min", "RFive"), ("15min", "RFifteen")):
        lr = leadlag(df, krs, fq, lags=2, refresh=True)
        macro(f"ll{tg}N", f"{lr['n']:,}")
        for key_, tag in (("q_on_k", "QonK"), ("k_on_q", "KonQ"), ("q_on_k0", "QonKz"), ("k_on_q0", "KonQz")):
            macro(f"ll{tg}{tag}", fmt(lr[key_][0]))
            macro(f"ll{tg}{tag}SE", fmt(lr[key_][1]))
    for key_, tag in (("q_on_k", "QonK"), ("k_on_q", "KonQ"), ("q_on_k0", "QonKz"), ("k_on_q0", "KonQz")):
        macro(f"ll{tag}", fmt(ll[key_][0]))
        macro(f"ll{tag}SE", fmt(ll[key_][1]))

    # ---- activity difference-in-differences (pure secondary trades)
    kr_long = pd.concat([x.assign(ticker=tk) for tk, x in krs.items()])
    did, ev, Pd = did_activity_v2(sec_clean, kr_long)
    for y, tag in (("share_n", "N"), ("share_usd", "Usd")):
        b, se, pv = did[y]
        macro(f"did{tag}", fmt(b * 100, 1))
        macro(f"did{tag}SE", fmt(se * 100, 1))
        macro(f"did{tag}P", "below 0.001" if pv < 0.001 else fmt(pv, 3))
    names = {-4: "MFour", -3: "MThree", -2: "MTwo", 0: "Zero", 1: "One", 2: "Two", 3: "Three"}
    for r, nm in names.items():
        if r in ev:
            macro(f"didEv{nm}", fmt(ev[r][0] * 100, 1))
            macro(f"didEv{nm}SE", fmt(ev[r][1] * 100, 1))
    macro("didPreP", fmt(ev["pretest"], 2))
    macro("didNUnits", f"{Pd.unit.nunique()}")
    macro("didNWeeks", f"{Pd.week.nunique()}")
    pl, _, _ = did_activity_v2(sec_clean, kr_long, placebo=pd.Timestamp("2026-04-11 00:00", tz="UTC"))
    macro("didPlacebo", fmt(pl["share_n"][0] * 100, 1))
    macro("didPlaceboSE", fmt(pl["share_n"][1] * 100, 1))
    did_all, _, _ = did_activity_v2(sec, kr_long)
    macro("didAllN", fmt(did_all["share_n"][0] * 100, 1))
    # weekly dark-window volume levels
    darkk = kr_long[dark(pd.Series(kr_long.index, index=kr_long.index))]
    for pp, tag in ((False, "Pre"), (True, "Post")):
        lo_t, hi_t = (ACT_START, ENGINE_START) if not pp else (ENGINE_START, df.time.max())
        wks = (hi_t - lo_t).days / 7
        zk = darkk[(darkk.index > lo_t) & (darkk.index <= hi_t)]
        zv = sec[dark(sec.time) & (sec.time > lo_t) & (sec.time <= hi_t)]
        macro(f"volKr{tag}", fmt(zk.usd.sum() / wks / 1e3, 0))
        macro(f"volVen{tag}", fmt((zv.usd * zv.w).sum() / wks / 1e3, 0))

    # ---- event figure
    pr = df[df.time >= ACT_START]
    b = pr["time"].dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time.dt.tz_localize("UTC")
    ev_fig = {"primary_usd": pr[dark(pr["time"])].groupby(b[dark(pr["time"])])["usd"].sum()
              .reindex(pd.date_range(b.min(), b.max(), freq="7D"), fill_value=0)}
    for name, t, w in (("Ondo venues", sec_clean["time"], sec_clean["w"]), ("Kraken xStocks", pd.Series(kr_long.index), None)):
        t = t.reset_index(drop=True)
        w = pd.Series(1.0, index=t.index) if w is None else w.reset_index(drop=True)
        keep = t >= ACT_START
        t, w = t[keep], w[keep]
        bb = t.dt.tz_localize(None).dt.to_period("2W-SUN").dt.start_time.dt.tz_localize("UTC")
        ev_fig[name] = ((w * dark(t)).groupby(bb).sum() / w.groupby(bb).sum()).iloc[:-1]
    fig_event(ev_fig, RES / "fig_event.pdf")

    # ---- band test without same-transaction fills and WETH-priced trades
    J = band_test(df, sec_clean)
    macro("bandNExcl", f"{len(sec) - len(sec_clean):,}")
    for tag, m in (("PostDark", J.post & J.dark), ("PostOpen", J.post & ~J.dark), ("PreOpen", ~J.post & ~J.dark)):
        z = J[m]
        macro(f"band{tag}N", f"{len(z):,}")
        macro(f"band{tag}In", fmt((z.outside <= 0).mean() * 100, 0))
        macro(f"band{tag}InTen", fmt((z.outside <= 10).mean() * 100, 0))
        macro(f"band{tag}Med", fmt(z.outside.median(), 1))
    # band distance net of the issuer's own half-spread: open hours, pre vs post, same tokens
    J["dist_norm"] = J.outside - (np.log(J.mint / J.redeem) / 2 * 1e4)
    for tag, m in (("PostOpen", J.post & ~J.dark), ("PreOpen", ~J.post & ~J.dark)):
        macro(f"band{tag}MatchMin", fmt(np.median(np.minimum(abs((J[m].time - J[m].tm).dt.total_seconds()),
                                                             abs((J[m].time - J[m].tr).dt.total_seconds()))) / 60, 1))

    # ---- venues of priced secondary trades
    vb = sec_clean.target.str.lower().map(VENUES).fillna("Other").value_counts(normalize=True) * 100
    for nm, tag in (("CoW Protocol", "Cow"), ("Ondo resolver", "Resolver"), ("Filler contract", "Filler"), ("Other", "Other")):
        macro(f"ven{tag}", fmt(vb.get(nm, 0.0), 0))
    nrec = sum(1 for f in (DATA / "onchain" / "ondo").glob("receipts_on_*.jsonl") for _ in open(f))
    macro("stkRecN", f"{nrec:,}")
    macro("stkRecPriced", fmt(sec.tx.nunique() / nrec * 100, 0))

    # ---- Sunday 18:00-20:00 with five-minute futures, unlevered index tokens
    FW, fo = futures_window5(df)
    if fo:
        macro("fwN", f"{fo['n']}")
        macro("fwNOut", f"{fo['n_out']}")
        macro("fwOut", fmt(fo["n_out"] / fo["n"] * 100, 0))
        macro("fwWeekends", f"{fo['n_wk']}")
        macro("fwTickers", ", ".join(fo["tickers"]))
        macro("fwRight", fmt(fo["right"] * 100, 0))
        for col, tag in (("g_later", "Later"), ("g_open", "Open")):
            r_ = fo[col]
            macro(f"fwGain{tag}", fmt(r_["mean"], 1))
            macro(f"fwGain{tag}Wk", fmt(r_["wk_mean"], 1))
            macro(f"fwGain{tag}Pos", f"{r_['wk_pos']}")
            macro(f"fwGain{tag}NWk", f"{r_['n_wk']}")
            macro(f"fwGain{tag}P", fmt(r_["p"], 3))
        macro("fwMinP", fmt(2 / 2 ** fo["g_later"]["n_wk"], 3))
    import statsmodels.formula.api as smf2
    T = crossed_trades(df)
    T.to_pickle(DATA / "onchain" / "ondo" / "crossed_trades.pkl")
    Tw = T[T.overlap]
    macro("cxN", f"{len(T):,}")
    macro("cxNOpp", f"{len(Tw):,}")
    macro("cxCrossed", f"{int(T.cross.sum()):,}")
    macro("cxCrossedSame", f"{int((T.cross & T.same_user).sum()):,}")
    for ch in ("eth", "bsc"):
        macro(f"cxCrossed{ch.capitalize()}", f"{int(T[T.chain == ch].cross.sum()):,}")
    E = episodes(T)
    big = E.iloc[0]
    in_ep = (T.time >= big.start) & (T.time <= big.end)
    macro("cxEpStart", big.start.tz_convert(NY).strftime("%-d %B %H:%M"))
    macro("cxEpEnd", big.end.tz_convert(NY).strftime("%H:%M"))
    macro("cxEpTrades", f"{int(big.trades):,}")
    macro("cxEpUSD", f"{big.usd / 1e6:.1f}")
    macro("cxEpTokens", f"{int(big.tokens)}")
    macro("cxEpGap", fmt(big.gap, 0))
    macro("cxEpShare", fmt(big.trades / T.cross.sum() * 100, 0))
    macro("cxNEpisodes", f"{len(E)}")
    for tag, Z in (("All", Tw), ("ExEp", Tw[~in_ep.loc[Tw.index]])):
        Z = Z.assign(y=Z.cross.astype(float) * 100, o=Z.open.astype(float), pl=Z.placebo.astype(float),
                     tk=Z.asset, d=Z.day.astype(str))
        m = smf2.ols("y ~ o + pl + C(tk) + C(d)", data=Z).fit(cov_type="cluster", cov_kwds={"groups": Z.d})
        macro(f"cxB{tag}", fmt(m.params["o"], 1))
        macro(f"cxB{tag}SE", fmt(m.bse["o"], 1))
        macro(f"cxPl{tag}", fmt(m.params["pl"], 1))
        macro(f"cxPl{tag}SE", fmt(m.bse["pl"], 1))
        macro(f"cxShareOpen{tag}", fmt(Z[Z.open == 1].cross.mean() * 100, 1))
        macro(f"cxShareOther{tag}", fmt(Z[(Z.open == 0) & (Z.pl == 0)].cross.mean() * 100, 1))
        macro(f"cxSharePlacebo{tag}", fmt(Z[Z.pl == 1].cross.mean() * 100, 1))
        if tag == "ExEp":
            days = sorted(Z[Z.cross].day.unique())
            loo = [Z[(Z.day != d) & (Z.open == 1)].cross.mean() - Z[(Z.day != d) & (Z.open == 0) & (Z.pl == 0)].cross.mean()
                   for d in days]
            macro("cxLooMin", fmt(min(loo) * 100, 1))
            macro("cxLooMax", fmt(max(loo) * 100, 1))
            macro("cxDays", f"{len(days)}")
            Zs = Z[Z.same_user]
            ms = smf2.ols("y ~ o + pl + C(tk) + C(d)", data=Zs).fit(cov_type="cluster", cov_kwds={"groups": Zs.d})
            macro("cxBSame", fmt(ms.params["o"], 1))
            macro("cxBSameSE", fmt(ms.bse["o"], 1))
    macro("cxSameUser", fmt((T[T.cross].same_user).mean() * 100, 0))
    # riskless profit: same-user crossed pairs, gap times the smaller leg
    C_ = T[T.cross & T.same_user].sort_values("time").drop_duplicates(["asset", "o_signed", "o_price", "o_user"])
    prof = (np.minimum(C_.usd, C_.o_usd) * C_.gap / 1e4)
    macro("cxProfitSame", f"{prof.sum() / 1e3:,.0f}")
    macro("cxProfitSameEp", f"{prof[in_ep.loc[C_.index]].sum() / 1e3:,.0f}")
    macro("cxProfitSameOut", f"{prof[~in_ep.loc[C_.index]].sum() / 1e3:,.0f}")
    macro("cxSameUserExEp", fmt(T[T.cross & ~in_ep].same_user.mean() * 100, 0))
    # crossing rate per opportunity by month, excluding the episode
    Zm = Tw[~in_ep.loc[Tw.index]]
    mm = Zm.groupby(Zm.time.dt.tz_convert(NY).dt.strftime("%b")).cross.mean() * 100
    macro("cxMonthlyRate", ", ".join(f"{k} {v:.1f}\\%" for k, v in mm.reindex(["Jun", "Jul", "Aug", "Sep", "Oct"]).dropna().items()))
    mc = T[T.cross].groupby(T[T.cross].time.dt.tz_convert(NY).dt.strftime("%b")).size()
    macro("cxMonthly", ", ".join(f"{k} {v}" for k, v in mc.reindex(["Jun", "Jul", "Aug", "Sep", "Oct"]).fillna(0).astype(int).items()))
    # mechanism: pairs signed in the same second cannot cross under one input with any delay
    Tw2 = Tw.assign(lag=(Tw.signed - Tw.o_signed).dt.total_seconds())
    for L, tag in ((0, "Zero"), (2, "Two")):
        z = Tw2[Tw2.lag <= L]
        macro(f"cxSec{tag}N", f"{len(z):,}")
        macro(f"cxSec{tag}", f"{int(z.cross.sum()):,}")
        macro(f"cxSec{tag}Rate", fmt(z.cross.mean() * 100, 1))
        macro(f"cxSec{tag}Same", f"{int((z.cross & z.same_user).sum()):,}")
        ze = z[~in_ep.loc[z.index]]
        macro(f"cxSec{tag}ExEp", f"{int(ze.cross.sum()):,}")
    # opening-window sensitivity and removal of the largest episodes
    for w, tag in ((5, "Five"), (15, "Fifteen"), (30, "Thirty"), (60, "Sixty")):
        Z = Tw[~in_ep.loc[Tw.index]].assign(o=lambda q: near(q.time, OPENINGS, w).astype(float),
                                            y=lambda q: q.cross.astype(float) * 100, tk=lambda q: q.asset,
                                            d=lambda q: q.day.astype(str))
        m = smf2.ols("y ~ o + C(tk) + C(d)", data=Z).fit(cov_type="cluster", cov_kwds={"groups": Z.d})
        macro(f"cxWin{tag}", fmt(m.params["o"], 1))
        macro(f"cxWin{tag}SE", fmt(m.bse["o"], 1))
    for k in (3, 5):
        drop = pd.Series(False, index=T.index)
        for _, e in E.iloc[:k].iterrows():
            drop |= (T.time >= e.start) & (T.time <= e.end)
        Z = Tw[~drop.loc[Tw.index]].assign(y=lambda q: q.cross.astype(float) * 100, o=lambda q: q.open.astype(float),
                                           tk=lambda q: q.asset, d=lambda q: q.day.astype(str))
        m = smf2.ols("y ~ o + C(tk) + C(d)", data=Z).fit(cov_type="cluster", cov_kwds={"groups": Z.d})
        kn = {3: "Three", 5: "Five"}[k]
        macro(f"cxTop{kn}", fmt(m.params["o"], 1))
        macro(f"cxTop{kn}SE", fmt(m.bse["o"], 1))
    # randomization: rank of the opening hours' crossing rate among all hour-of-week sets of equal size
    Zr = Tw[~in_ep.loc[Tw.index]]
    hr = Zr.groupby("how").cross.agg(["sum", "size"])
    open_h = sorted({d * 24 + h for days, h, m in OPENINGS for d in days})
    open_h = [h for h in open_h if h in hr.index]
    obs = hr.loc[open_h, "sum"].sum() / hr.loc[open_h, "size"].sum()
    rng = np.random.default_rng(0)
    sims = []
    for _ in range(5000):
        pick = rng.choice(hr.index.values, len(open_h), replace=False)
        sims.append(hr.loc[pick, "sum"].sum() / hr.loc[pick, "size"].sum())
    macro("cxRandP", fmt(np.mean(np.array(sims) >= obs), 3))
    # ---- crossings over the whole sample: the attestation-lifetime option
    TA = crossed_trades(df, start=df.time.min() - pd.Timedelta("1s"))
    ep_all = (TA.time >= big.start) & (TA.time <= big.end)
    A = TA[TA.overlap & ~ep_all].copy()
    A["lb"] = pd.cut(A.lag, [-1, 2, 5, 10, 20, 30], labels=["0-2", "2-5", "5-10", "10-20", "20-30"])
    A["y"] = A.cross.astype(float) * 100
    A["o"] = A.open.astype(float)
    A["tk"], A["d"] = A.asset, A.day.astype(str)
    macro("lfN", f"{len(A):,}")
    macro("lfCrossed", f"{int(A.cross.sum()):,}")
    for pp, tag in ((False, "Pre"), (True, "Post")):
        z = A[A.post == pp]
        macro(f"lfRate{tag}", fmt(z.cross.mean() * 100, 2))
        macro(f"lfN{tag}", f"{len(z):,}")
        macro(f"lfOpen{tag}", fmt(z[z.open].cross.mean() * 100, 2))
        macro(f"lfOther{tag}", fmt(z[~z.open & ~z.placebo].cross.mean() * 100, 2))
    for ch in ("eth", "bsc"):
        for lb, nm in (("0-2", "Short"), ("10-20", "Long")):
            z = A[(A.chain == ch) & (A.lb == lb)]
            macro(f"lf{ch.capitalize()}{nm}", fmt(z.cross.mean() * 100, 2))
    lags = []
    for lb, nm in (("2-5", "A"), ("5-10", "B"), ("10-20", "C"), ("20-30", "D")):
        A[f"l{nm}"] = (A.lb == lb).astype(float)
        lags.append(f"l{nm}")
    m = fe_ols(A, "y", ["o"] + lags)
    macro("lfOpenB", fmt(m.params["o"], 2))
    macro("lfOpenBSE", fmt(m.bse["o"], 2))
    for nm in ("A", "B", "C", "D"):
        macro(f"lfLag{nm}", fmt(m.params[f"l{nm}"], 2))
        macro(f"lfLag{nm}SE", fmt(m.bse[f"l{nm}"], 2))
    Ap = A[~A.post]
    mp = fe_ols(Ap, "y", ["o"] + lags)
    macro("lfOpenBPre", fmt(mp.params["o"], 2))
    macro("lfOpenBPreSE", fmt(mp.bse["o"], 2))
    mr = A.groupby("month").agg(n=("cross", "size"), rate=("cross", "mean"))
    macro("lfMonthMar", fmt(mr.loc["2026-03", "rate"] * 100, 2))
    macro("lfMonthMay", fmt(mr.loc["2026-05", "rate"] * 100, 2))
    macro("lfMonthAug", fmt(mr.loc["2026-08", "rate"] * 100, 2))
    macro("lfMonthOct", fmt(mr.loc["2026-10", "rate"] * 100, 2))
    macro("lfOppMar", f"{int(mr.loc['2026-03', 'n']):,}")
    macro("lfOppMay", f"{int(mr.loc['2026-05', 'n']):,}")
    fig_crossed(TA, RES / "fig_crossed.pdf", A)
    # attestation lifetime and quote age per chain (signing-to-execution latency)
    ttl = ttl_by_chain(df)
    for ch in ("eth", "bsc"):
        z = df[df.chain == ch]
        age = ttl[ch] - (z.expiration - z.ts)
        cn = ch.capitalize()
        macro(f"ttl{cn}", f"{int(ttl[ch])}")
        macro(f"ageMed{cn}", fmt(age.median(), 0))
        macro(f"ageNinety{cn}", fmt(age.quantile(0.9), 0))

    qd = quote_delay(df)
    macro("qdN", f"{qd['n']}")
    macro("qdNWk", f"{qd['n_wk']}")
    for L, tag in ((0, "Zero"), (5, "Five"), (15, "Fifteen"), (30, "Thirty"), (60, "Sixty")):
        if L in qd:
            macro(f"qdB{tag}", fmt(qd[L][0]))
            macro(f"qdB{tag}SE", fmt(qd[L][1]))
            macro(f"qdR{tag}", fmt(qd[L][2]))
            macro(f"qdN{tag}", f"{qd[L][3]}")
    macro("qdTopTwo", fmt(qd.get("top2", np.nan) * 100, 0))
    # half-spread around the futures open: index tokens vs single stocks, Sunday afternoon and evening
    S5 = half_spreads(df, "1min")
    S5 = S5[S5.post]
    tk_by_asset = df.drop_duplicates("asset").set_index("asset")["ticker"]
    ny5 = S5.time.dt.tz_convert(NY)
    S5 = S5.assign(dow=ny5.dt.dayofweek, hr=ny5.dt.hour)
    S5 = S5[S5.time.dt.tz_convert(NY).dt.date != pd.Timestamp("2026-07-12").date()]
    for nm, (h0, h1) in (("PreFut", (14, 18)), ("FutOpen", (18, 20)), ("Overnight", (20, 23))):
        z = S5[(S5.dow == 6) & (S5.hr >= h0) & (S5.hr < h1)]
        macro(f"hsSun{nm}", fmt(z.hs.median() * 1e4, 1) if len(z) >= 20 else "n/a")
        macro(f"hsSun{nm}N", f"{len(z)}")

    # ---- wild-card value and informed flow
    O = option_value(df, krs, S)
    O["out"] = abs(O.dev) > O.hs
    O["gain_k"] = (abs(O.dev) - O.hs).clip(lower=0) * 1e4
    O["right"] = np.sign(O.dev) == O.sgn
    macro("optN", f"{len(O):,}")
    macro("optShareOut", fmt(O.out.mean() * 100, 0))
    macro("optValue", fmt((O.gain_k * O.usd).sum() / O.usd.sum(), 1))
    oo = O[O.out].assign(g_dir=lambda q: (np.sign(q.dev) * q.mon_mid - q.hs) * 1e4)
    macro("optMonday", fmt((oo.g_dir * oo.usd).sum() / oo.usd.sum(), 1))
    lo, hi = boot_ci({d: g for d, g in oo.groupby("close_day")}, lambda q: (q.g_dir * q.usd).sum() / q.usd.sum(), 1000)
    macro("optMondayLo", fmt(lo, 1))
    macro("optMondayHi", fmt(hi, 1))
    grp = {d: g for d, g in O.groupby("close_day")}
    lo, hi = boot_ci(grp, lambda q: q[q.out].right.mean() * 100, 1000)
    macro("optRight", fmt(O[O.out].right.mean() * 100, 0))
    macro("optRightLo", fmt(lo, 0))
    macro("optRightHi", fmt(hi, 0))
    macro("optRightN", f"{int(O.out.sum()):,}")

    # ---- weekend flow vs Monday gap: regression and minimum detectable effect
    Pc = closure_panel(df, col="mid")
    Pc = Pc[Pc.post & (Pc.span == 3)]
    cpm = closure_panel(df, col="mid")
    MO = markout(df, cpm[cpm.span == 3])
    if len(MO):
        macro("moN", f"{len(MO):,}")
        macro("moIssuer", fmt((MO.issuer * MO.usd).sum() / MO.usd.sum(), 1))
        lo, hi = boot_ci({d: g for d, g in MO.groupby("close_day")}, lambda q: (q.issuer * q.usd).sum() / q.usd.sum(), 1000)
        macro("moIssuerLo", fmt(lo, 0))
        macro("moIssuerHi", fmt(hi, 0))
        vol_tk = {}
        for tk in MO.ticker.unique():
            try:
                c_ = closures(stock_daily(tk))
                vol_tk[tk] = float(np.log(c_.p_open / c_.p_close).std())
            except Exception:  # noqa: BLE001
                pass
        MO["vol"] = MO.ticker.map(vol_tk)
        MO = MO.dropna(subset=["vol"])
        tv = pd.Series(vol_tk).dropna()
        terc = pd.qcut(tv.rank(method="first"), 3, labels=["Low", "Mid", "High"])   # terciles of tokens
        MO["terc"] = MO.ticker.map(terc)
        for t_, z in MO.groupby("terc", observed=True):
            macro(f"moIssuer{t_}", fmt((z.issuer * z.usd).sum() / z.usd.sum(), 1))
            lo, hi = boot_ci({d: g for d, g in z.groupby("close_day")}, lambda q: (q.issuer * q.usd).sum() / q.usd.sum(), 1000)
            macro(f"moIssuer{t_}Lo", fmt(lo, 0))
            macro(f"moIssuer{t_}Hi", fmt(hi, 0))
            macro(f"moIssuer{t_}Tk", f"{z.ticker.nunique()}")
        tw = MO.groupby(["ticker", "close_day"]).apply(lambda q: pd.Series({"m": np.average(q.issuer, weights=q.usd),
                                                                              "vol": q.vol.iloc[0] * 1e4, "usd": q.usd.sum()})).reset_index()
        mr = smf.wls("m ~ vol", data=tw, weights=tw.usd).fit(cov_type="cluster", cov_kwds={"groups": tw.close_day.astype(str)})
        macro("moSlope", fmt(mr.params["vol"] * 100, 1))
        macro("moSlopeSE", fmt(mr.bse["vol"] * 100, 1))
    Fl = weekend_flow(df, Pc)
    Fl["z"] = Fl.net / Fl.usd
    gsd = Fl.groupby("ticker").g.transform("std").replace(0, np.nan)
    Fl["gs"] = Fl.g / gsd
    Fl = Fl.dropna(subset=["gs"])
    m = smf.ols("gs ~ z", data=Fl).fit(cov_type="cluster", cov_kwds={"groups": Fl.close_day.astype(str)})
    macro("flowB", fmt(m.params["z"]))
    macro("flowSE", fmt(m.bse["z"]))
    macro("flowMDE", fmt(2.8 * m.bse["z"]))
    macro("stkFlowN", f"{len(Fl)}")
    hit = (np.sign(Fl.net) == np.sign(Fl.g)).mean()
    hlo, hhi = boot_ci({d: g for d, g in Fl.groupby("close_day")}, lambda q: (np.sign(q.net) == np.sign(q.g)).mean() * 100, 1000)
    macro("stkFlowHit", fmt(hit * 100, 0))
    macro("stkFlowHitLo", fmt(hlo, 0))
    macro("stkFlowHitHi", fmt(hhi, 0))

    # ---- robustness of the matched comparison
    R = robustness_v2(post, krs)
    R.to_csv(RES / "robust_capture.csv", index=False)
    write_robust_table(R, RES / "tab_robust.tex")
    macro("robLoMin", fmt(min(R["Sun 20 lo"].min(), R["Mon 03 lo"].min())))
    macro("robHiMax", fmt(max(R["Sun 20 hi"].max(), R["Mon 03 hi"].max())))
    macro("stkVenN", f"{len(sec):,}")
    macro("stkVenPrimShare", fmt(sec.primary_in_tx.mean() * 100, 0))
    macro("stkKrN", f"{len(kr_long):,}")
    write_macros()
    print(f"wrote {len(MACROS)} macros")
    for k_, v_ in sorted(MACROS.items()):
        print(k_, v_)


def robustness_v2(post, krs):
    """Matched issuer-minus-Kraken capture at Sunday 20:00 and Monday 03:00 (90% bootstrap interval), with
    the levels on the same matched observations, under alternative choices."""
    kr_tk = set(krs)
    base = post[post.ticker.isin(kr_tk)]
    top5 = base.groupby("ticker").usd.sum().sort_values(ascending=False).index[:3]
    krw = {tk: x.assign(w=x["usd"])[["price", "w"]] for tk, x in krs.items()}
    variants = [
        ("Baseline: 2-hour windows, issuer mid", series_from(base, "mid"), dict(width="2h"), dict(width="2h", min_base=3)),
        ("1-hour windows", series_from(base, "mid"), dict(width="1h"), dict(width="1h", min_base=3)),
        ("3-hour windows", series_from(base, "mid"), dict(width="3h"), dict(width="3h", min_base=3)),
        ("Value-weighted prices", series_from(base, "mid"), dict(width="2h", how="vwap"), dict(width="2h", min_base=3, how="vwap")),
        ("Attested prices, no mid adjustment", series_from(base, "price"), dict(width="2h"), dict(width="2h", min_base=3)),
        ("Three largest tokens dropped", series_from(base[~base.ticker.isin(top5)], "mid"), dict(width="2h"), dict(width="2h", min_base=3)),
    ]
    rows = []
    for name, qser, qa, ka in variants:
        Q = hourly_panel(qser, **qa)
        K = hourly_panel({k: v for k, v in krw.items()}, **ka)
        K = K[K.post]
        Q = Q[Q.kind == "stock"]
        if name == "Idiosyncratic gaps":
            Q, K = idio_gaps(Q), idio_gaps(K)
        r = {"Variant": name}
        for lab in ("Sun 20", "Mon 03"):
            J = Q.merge(K, on=["ticker", "close_day"], suffixes=("_q", "_k")).dropna(subset=[f"{lab}_q", f"{lab}_k"])
            J = J.rename(columns={"g_q": "g"})
            if len(J) >= 10:
                r[f"{lab} Q"] = np.cov(J[f"{lab}_q"], J.g)[0, 1] / np.var(J.g, ddof=1)
                r[f"{lab} K"] = np.cov(J[f"{lab}_k"], J.g)[0, 1] / np.var(J.g, ddof=1)
            else:
                r[f"{lab} Q"] = r[f"{lab} K"] = np.nan
            t = tost(Q, K, lab)
            r[f"{lab} diff"], r[f"{lab} lo"], r[f"{lab} hi"], r[f"{lab} n"] = t["k"], t["lo90"], t["hi90"], t["n"]
        rows.append(r)
    return pd.DataFrame(rows)


def write_robust_table(R, path):
    def f(x):
        return "--" if not np.isfinite(x) else f"{x:.2f}"
    short = {"Baseline: 2-hour windows, issuer mid": "Baseline", "1-hour windows": "1-hour windows",
             "3-hour windows": "3-hour windows", "Value-weighted prices": "Value-weighted",
             "Attested prices, no mid adjustment": "Attested price", "Three largest tokens dropped": "Top three dropped"}
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small",
             r"\caption{Matched weekend capture, ten single stocks on Ondo and Kraken, post-switch weekends. Q: issuer mid. K: Kraken. 90\% bootstrap intervals in brackets. Baseline: 2-hour windows, issuer mid.}",
             r"\label{tab:robust}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{Sunday 20:00} & \multicolumn{3}{c}{Monday 03:00} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Variant & Q & K & Q$-$K & Q & K & Q$-$K \\", r"\midrule"]
    for _, r in R.iterrows():
        lines.append(f"{short.get(r['Variant'], r['Variant'])} & {f(r['Sun 20 Q'])} & {f(r['Sun 20 K'])} & {f(r['Sun 20 diff'])} "
                     f"& {f(r['Mon 03 Q'])} & {f(r['Mon 03 K'])} & {f(r['Mon 03 diff'])} \\\\")
        lines.append(f"\\multicolumn{{3}}{{l}}{{}} & {{\\scriptsize [{f(r['Sun 20 lo'])}, {f(r['Sun 20 hi'])}]}} & "
                     f"\\multicolumn{{2}}{{l}}{{}} & {{\\scriptsize [{f(r['Mon 03 lo'])}, {f(r['Mon 03 hi'])}]}} \\\\[1pt]")
    lines.append(r"\midrule")
    lines.append(f"$n$ (baseline) & \\multicolumn{{3}}{{c}}{{{int(R.iloc[0]['Sun 20 n'])}}} & \\multicolumn{{3}}{{c}}{{{int(R.iloc[0]['Mon 03 n'])}}} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
