#!/usr/bin/env python3
"""
Where is a tokenized stock's price formed when its exchange is closed?

For each weekend and token we line up every price that trades: Kraken xStocks trades, Bybit, Gate and MEXC
5-minute bars (xStocks and Ondo tokens), Hyperliquid perpetuals, Ethereum DEX pools of Ondo tokens, the
issuer's signed mid-quote, and E-mini futures for the index ETFs. On a common grid we estimate a vector
error-correction model with the known cointegrating vectors (log price differences) and compute Hasbrouck
(1995) information shares (bounds over Cholesky orderings, midpoint reported) and Gonzalo-Granger (1995)
component weights, by weekend segment:

  dark      Friday 20:00 to Sunday 18:00 New York: no reference market open
  futures   Sunday 18:00 to 20:00: index futures open
  overnight Sunday 20:00 to Monday 04:00: overnight equity session
  premarket Monday 04:00 to 09:30
  weekday   regular hours Monday-Friday 09:30-16:00 against the underlying's 5-minute price (baseline)

Also: variance ratios of weekend returns by venue (noise), the permanent share of the weekend move, and
Roll spread estimates by venue and segment (liquidity).

Output: results/ds_numbers.tex, results/tab_is.tex, results/tab_vr.tex, results/fig_is_a.pdf, results/fig_is_b.pdf
"""
import itertools
import json

import numpy as np
import pandas as pd

import dex_analysis as X
import stocks_analysis as S

V5 = S.DATA / "venues5m"
M = {}
GRID = "15min"
GRID_FINE = "5min"
TICKERS = ["SPY", "QQQ", "NVDA", "TSLA", "AAPL", "GOOGL", "MSFT", "AMZN", "META", "COIN", "MSTR", "CRCL"]
VENUE_LABEL = {"kraken": "Kraken xStocks", "bybit_x": "Bybit xStocks", "gate_x": "Gate xStocks", "mexc_x": "MEXC xStocks",
               "gate_on": "Gate Ondo", "mexc_on": "MEXC Ondo", "hl_perp": "Hyperliquid perp", "dex": "Ethereum DEX",
               "issuer": "Issuer quote", "futures": "Index futures", "stock": "Underlying"}
FIXED = {"xstocks": ["kraken", "bybit_x", "mexc_x"], "ondo": ["issuer", "mexc_on", "dex"], "leaders": ["bybit_x", "mexc_on", "kraken", "issuer"],
         "perp": ["hl_perp", "bybit_x", "mexc_on", "kraken"], "perpx": ["hl_perp", "bybit_x", "mexc_x", "kraken"],
         "etf": ["futures", "kraken", "issuer"], "stockpre": ["stock", "bybit_x", "kraken", "issuer"]}
DARK_ONLY = ("xstocks", "ondo", "leaders", "perp", "perpx")
SEGMENTS = {"dark": (("fri", 20), ("sun", 18)), "futures": (("sun", 18), ("sun", 20)),
            "overnight": (("sun", 20), ("mon", 4)), "premarket": (("mon", 4), ("mon", 9.5))}


def macro(k, v):
    M[k] = v


def f(x, nd=1):
    return "--" if x is None or not np.isfinite(x) else f"{x:,.{nd}f}"


# ---------------------------------------------------------------- price series: one Series of log prices per venue
def yahoo_5m(sym):
    p = S.DATA / "stocks" / f"{sym}_5m.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text())["chart"]["result"][0]
    t = pd.to_datetime(j["timestamp"], unit="s", utc=True) + pd.Timedelta("5min")
    return pd.Series(j["indicators"]["quote"][0]["close"], index=t).dropna().sort_index()


def load_series(df_mid, kr, dex):
    """dict ticker -> dict venue -> Series(time, price) of trade or bar prices (not yet on a grid)."""
    out = {}
    for tk in TICKERS:
        d = {}
        if tk in kr:
            d["kraken"] = kr[tk]["price"]
        for venue in ("bybit_x", "gate_x", "mexc_x", "gate_on", "mexc_on", "hl_perp"):
            parts = []
            for folder in (V5, S.DATA / "venues15m"):     # 5-minute bars, plus 15-minute bars where 5-minute history is short
                p = folder / venue / f"{tk}.csv"
                if p.exists():
                    c = pd.read_csv(p)
                    c = c[c.qv > 0]
                    parts.append(pd.Series(c.close.values, index=pd.to_datetime(c.t, unit="s", utc=True)))
            if parts:
                s = pd.concat(parts).sort_index()
                d[venue] = s[~s.index.duplicated(keep="first")]
        x = dex[dex.ticker == tk]
        if len(x):
            d["dex"] = x.set_index("time").sort_index()["mid"]
        q = df_mid[(df_mid.ticker == tk) & (df_mid.time > S.ENGINE_START)]
        if len(q):
            d["issuer"] = q.set_index("time").sort_index()["mid"]
        fut = {"SPY": "ES=F", "QQQ": "NQ=F"}.get(tk)
        if fut:
            s = yahoo_5m(fut)
            if s is not None:
                d["futures"] = s
        s = yahoo_5m(tk)
        if s is not None:
            d["stock"] = s
        out[tk] = {k: v[~v.index.duplicated(keep="last")] for k, v in d.items() if len(v) > 10}
    return out


def yahoo_5m_usd(sym):
    p = S.DATA / "stocks" / f"{sym}_5m.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text())["chart"]["result"][0]
    t = pd.to_datetime(j["timestamp"], unit="s", utc=True) + pd.Timedelta("5min")
    q = j["indicators"]["quote"][0]
    return (pd.Series(q["volume"], index=t, dtype=float) * pd.Series(q["close"], index=t, dtype=float)).dropna().sort_index()


def load_volume(df, kr, dex):
    """dict ticker -> dict venue -> Series(time, dollars traded) per trade or bar, for the venues in load_series."""
    out = {}
    for tk in TICKERS:
        d = {}
        if tk in kr:
            d["kraken"] = kr[tk]["usd"]
        for venue in ("bybit_x", "gate_x", "mexc_x", "gate_on", "mexc_on", "hl_perp"):
            p5 = V5 / venue / f"{tk}.csv"
            s5 = None
            if p5.exists():
                c = pd.read_csv(p5)
                s5 = pd.Series(c.qv.values, index=pd.to_datetime(c.t, unit="s", utc=True)).sort_index()
            p15 = S.DATA / "venues15m" / venue / f"{tk}.csv"
            s15 = None
            if p15.exists():
                c = pd.read_csv(p15)
                s15 = pd.Series(c.qv.values, index=pd.to_datetime(c.t, unit="s", utc=True)).sort_index()
                if s5 is not None and len(s5):   # 15-minute bars only where the 5-minute history does not reach
                    s15 = s15[(s15.index < s5.index.min()) | (s15.index > s5.index.max())]
            parts = [x for x in (s5, s15) if x is not None and len(x)]
            if parts:
                s = pd.concat(parts).sort_index()
                d[venue] = s.groupby(level=0).sum()
        x = dex[dex.ticker == tk]
        if len(x):
            d["dex"] = x.set_index("time").sort_index()["usd"]
        q = df[(df.ticker == tk) & (df.time > S.ENGINE_START)]
        if len(q):
            d["issuer"] = (q.price * q.qty).set_axis(q.time).sort_index() if "usd" not in q else q.set_index("time").sort_index()["usd"]
        s = yahoo_5m_usd(tk)
        if s is not None:
            d["stock"] = s
        out[tk] = {k: v.groupby(level=0).sum() for k, v in d.items() if len(v) > 10}
    return out


def ny(day, hour):
    h = int(hour)
    return pd.Timestamp(day.year, day.month, day.day, h, int(round((hour - h) * 60)), tz=S.NY).tz_convert("UTC")


def segment_bounds(c, seg):
    (d0, h0), (d1, h1) = SEGMENTS[seg]
    day = {"fri": c.close_day, "sun": c.open_day - pd.Timedelta("1D"), "mon": c.open_day}
    return ny(day[d0], h0), ny(day[d1], h1)


def on_grid(series, t0, t1, step, min_updates=0.15):
    """Log prices of each venue on a grid in [t0, t1], last observation carried forward from up to three days
    before t0 (so the underlying starts a Monday segment at Friday's close); venues with fewer than
    min_updates new observations per grid point are dropped."""
    idx = pd.date_range(t0, t1, freq=step, tz="UTC")
    cols, upd = {}, {}
    for k, s in series.items():
        s = s[(s.index > t0 - pd.Timedelta("3D")) & (s.index <= t1)]
        if s.empty:
            continue
        n_new = s[(s.index > t0)].index.floor(step).nunique()
        if n_new < min_updates * len(idx) or n_new < 8:
            continue
        g = s.reindex(s.index.union(idx)).ffill().reindex(idx)
        if g.isna().any():
            continue
        cols[k] = np.log(g.values)
        upd[k] = n_new / len(idx)
    return pd.DataFrame(cols, index=idx), upd


def refresh_grid(series, t0, t1, step, min_updates=0.15):
    """Refresh-time sample of the venues that would enter the grid in [t0, t1]: the first sample point is the time
    by which every venue has posted once, and each next point the time by which every venue has posted again
    (Barndorff-Nielsen, Hansen, Lunde and Shephard 2011). Each venue's price at a point is its latest. No price
    is carried across a point at which the venue did not post, so the sample is synchronous by construction."""
    idx = pd.date_range(t0, t1, freq=step, tz="UTC")
    obs = {}
    for k, s in series.items():
        x = s[(s.index > t0) & (s.index <= t1)]
        n_new = x.index.floor(step).nunique()
        if n_new < min_updates * len(idx) or n_new < 8:
            continue
        obs[k] = x[~x.index.duplicated(keep="last")].sort_index()
    if len(obs) < 2:
        return pd.DataFrame(), {}
    times = {k: v.index.values for k, v in obs.items()}
    pos = {k: 0 for k in obs}
    taus = []
    tau = max(t[0] for t in times.values())
    while True:
        taus.append(tau)
        nxt = []
        for k, t in times.items():
            i = np.searchsorted(t, np.datetime64(tau), side="right")
            if i >= len(t):
                nxt = None
                break
            nxt.append(t[i])
        if nxt is None:
            break
        tau = max(nxt)
    taus = pd.DatetimeIndex(taus)
    cols = {}
    for k, v in obs.items():
        i = np.searchsorted(v.index.values, taus.values, side="right") - 1
        cols[k] = np.log(v.values[i])
    return pd.DataFrame(cols, index=taus), {k: len(taus) / len(idx) for k in obs}


# ---------------------------------------------------------------- VECM with known cointegrating vectors
def vecm_shares(P, lags=None):
    """P: T x n log prices. Error-correction terms z_j = p_j - p_1. Returns Hasbrouck information-share bounds
    (min, max over Cholesky orderings) and Gonzalo-Granger weights, as arrays of length n, or None. Lags: two
    on long segments, one on short ones; the sample must hold at least six observations per parameter."""
    Y = P.values
    T, n = Y.shape
    if lags is None:
        lags = 2 if T >= 120 else 1
    if n < 2 or T < 6 * (1 + (n - 1) + n * lags) or T < 24:   # six observations per equation parameter
        return None
    dY = np.diff(Y, axis=0)
    z = (Y[:, 1:] - Y[:, [0]])[:-1]                       # z_{t-1}
    rows = []
    for t in range(lags, len(dY)):
        rows.append(np.concatenate([[1.0], z[t], dY[t - lags:t][::-1].ravel()]))
    Xr = np.array(rows)
    Yr = dY[lags:]
    if np.linalg.matrix_rank(Xr) < Xr.shape[1]:
        return None
    B, *_ = np.linalg.lstsq(Xr, Yr, rcond=None)         # (1 + (n-1) + n*lags) x n
    alpha = B[1:n].T                                      # n x (n-1)
    Gam = B[n:].T.reshape(n, lags, n).sum(axis=1)         # sum of short-run matrices, n x n
    U = Yr - Xr @ B
    Om = np.cov(U.T)
    # alpha-perp: null space of alpha'
    u, s_, vt = np.linalg.svd(alpha.T)
    a_perp = vt[-1]
    G = np.eye(n) - Gam
    denom = a_perp @ G @ np.ones(n)
    if abs(denom) < 1e-12:
        return None
    psi = a_perp / denom                                   # common row of the long-run impact matrix
    tot = psi @ Om @ psi
    if tot <= 0:
        return None
    # bounds: each venue ordered first (upper) and last (lower) in the Cholesky factorization; all
    # permutations when the system is small enough
    perms = itertools.permutations(range(n)) if n <= 5 else \
        [[j] + [i for i in range(n) if i != j] for j in range(n)] + [[i for i in range(n) if i != j] + [j] for j in range(n)]
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
    try:
        for perm in perms:
            p = list(perm)
            Fm = np.linalg.cholesky(Om[np.ix_(p, p)])
            c = (psi[p] @ Fm) ** 2 / tot
            inv = np.empty(n)
            inv[p] = c
            lo, hi = np.minimum(lo, inv), np.maximum(hi, inv)
    except np.linalg.LinAlgError:
        return None
    sg = a_perp / a_perp.sum() if abs(a_perp.sum()) > 1e-12 else np.full(n, np.nan)   # signed weights
    gg = np.abs(a_perp) / np.abs(a_perp).sum()
    return dict(lo=lo, hi=hi, mid=(lo + hi) / 2, gg=gg, ggneg=bool((sg < 0).any()), n=T)


# ---------------------------------------------------------------- noise and liquidity
def variance_ratio(p, k):
    """Lo and MacKinlay (1988) variance ratio with overlapping k-period returns: the one-period variance about the
    path's mean drift and the k-period variance about k times it, with the small-sample scaling that makes a
    random walk give one in expectation."""
    r = np.diff(p)
    n = len(r)
    if n < 2 * k + 4:
        return np.nan
    mu = (p[-1] - p[0]) / n
    va = np.sum((r - mu) ** 2) / (n - 1)
    rk = p[k:] - p[:-k]
    m = k * (n - k + 1) * (1 - k / n)
    return np.sum((rk - k * mu) ** 2) / m / va if va > 0 else np.nan


def vr_pooled(paths, k):
    """The same estimator for several paths that share one drift and one one-period variance but whose k-period
    returns never cross a path boundary (weekday regular hours pooled within a week)."""
    paths = [p for p in paths if len(p) > k + 1]
    if not paths:
        return np.nan
    r = np.concatenate([np.diff(p) for p in paths])
    n = len(r)
    if n < 4 * k + 4:
        return np.nan
    mu = r.mean()
    va = np.sum((r - mu) ** 2) / (n - 1)
    num, m = 0.0, 0.0
    for p in paths:
        nd = len(p) - 1
        rk = p[k:] - p[:-k]
        num += np.sum((rk - k * mu) ** 2)
        # the mean is estimated on all n pooled returns, so the small-sample factor is 1 - k/n, not 1 - k/nd:
        # E[(rk - k mu)^2] = k va (1 - k/n) for a random walk
        m += k * (nd - k + 1) * (1 - k / n)
    return num / m / va if va > 0 and m > 0 else np.nan


def vr_null(k, n_single, n_path, n_paths, reps=4000, seed=0):
    """Median of the two estimators under a random walk on the paper's grids: one path of n_single returns
    (a weekend segment) and n_paths pooled paths of n_path returns (a week of regular hours)."""
    rng = np.random.default_rng(seed)
    one = [variance_ratio(np.cumsum(rng.standard_normal(n_single + 1)), k) for _ in range(reps)]
    # the pooled walks carry a U-shaped intraday volatility and a daily volatility factor and pass through the same
    # time-of-day standardization as the data, with the profile estimated on 100 simulated days
    u = np.linspace(-1, 1, n_path)
    vol = 1 + 0.8 * u ** 2
    pooled = []
    for _ in range(max(1, reps // 20)):
        days = [rng.standard_normal(n_path) * vol * rng.choice([0.7, 1.0, 1.5]) for _ in range(100)]
        prof = np.mean([np.abs(d) for d in days], axis=0)
        for i in range(0, 100, n_paths):
            paths = [np.concatenate([[0.0], np.cumsum(d / prof * prof.mean())]) for d in days[i:i + n_paths]]
            pooled.append(vr_pooled(paths, k))
    return float(np.nanmedian(one)), float(np.nanmedian(pooled))


BAR_VENUES = ("bybit_x", "gate_x", "mexc_x", "gate_on", "mexc_on", "hl_perp", "stock")


def liq_stats(price, vol, t0, t1, bars, step="15min"):
    """Dollar volume per hour and Amihud-type price impact in a window: the sum of absolute log returns over
    15-minute bins with trading divided by the dollars traded in them, in bp per $10,000. A bar venue must have
    a bar inside the window, since its bars record zero volume when nothing trades; a trade-based venue must
    have a trade within three days of it, so that an empty window counts as zero rather than as missing."""
    v = vol[(vol.index > t0) & (vol.index <= t1)]
    if bars and v.empty:
        return None
    if not bars and not ((vol.index > t0 - pd.Timedelta("3D")) & (vol.index <= t1 + pd.Timedelta("3D"))).any():
        return None
    usd = float(v.sum()) if len(v) else 0.0
    hours = (t1 - t0) / pd.Timedelta("1h")
    p = price[(price.index > t0 - pd.Timedelta("3D")) & (price.index <= t1)]
    if usd <= 0 or len(p) < 2:
        return usd / hours, np.nan
    idx = pd.date_range(t0, t1, freq=step, tz="UTC")
    pb = np.log(p.reindex(p.index.union(idx)).ffill().reindex(idx).values)
    vb = v.groupby(v.index.ceil(step)).sum().reindex(idx).fillna(0).values
    r = np.abs(np.diff(pb))
    vb = vb[1:]
    ok = (vb > 0) & np.isfinite(r)
    if ok.sum() < 8:
        return usd / hours, np.nan
    return usd / hours, r[ok].sum() / vb[ok].sum() * 1e8


def roll_spread(p):
    """Roll (1984) effective spread from the serial covariance of price changes, in bp of price; zero changes
    are kept, and the estimate is zero when the covariance is positive."""
    r = np.diff(p)
    if len(r) < 20 or (r != 0).sum() < 10:
        return np.nan
    c = np.cov(r[:-1], r[1:])[0, 1]
    return 2 * np.sqrt(-c) * 1e4 if c < 0 else 0.0


def main():
    df = S.primary()
    df_mid = S.add_mid(df, S.half_spreads(df, "1min"))
    kr = S.kraken()
    Tdex = X.load()
    Tdex = Tdex[(Tdex.chain == "eth") & Tdex.quote_symbol.isin(["USDC", "USDT", "USDon"])]
    series = load_series(df_mid, kr, Tdex)
    volume = load_volume(df_mid, kr, Tdex)

    rows, vr_rows, roll_rows, perm_rows, pair_rows, liq_rows = [], [], [], [], [], []
    wk_paths = {}
    for tk, ser in series.items():
        try:
            cl = S.closures(S.stock_daily(tk))
        except Exception:  # noqa: BLE001
            continue
        cl = cl[(cl.t_close >= S.ACT_START) & (cl.t_open <= S.SAMPLE_END) & ((cl.open_day - cl.close_day).dt.days == 3)]
        for _, c in cl.iterrows():
            # weekend segments
            for seg, step in [(s_, GRID if s_ == "dark" else GRID_FINE) for s_ in SEGMENTS] + [("dark30", "30min"), ("darkref", GRID)]:
                t0, t1 = segment_bounds(c, "dark" if seg in ("dark30", "darkref") else seg)
                # the underlying has no price until its pre-market opens at 04:00; it enters that segment only, from
                # its first print, so that nothing is carried over from Friday's close
                sub = {k: (v[v.index > t0] if k == "stock" else v) for k, v in ser.items() if k != "stock" or seg == "premarket"}
                if seg == "premarket":
                    t0 = t0 + pd.Timedelta(step)
                # refresh-time sampling of the dark window as a check on the carried-forward grid
                P, upd = refresh_grid(sub, t0, t1, step) if seg == "darkref" else on_grid(sub, t0, t1, step)
                if P.shape[1] < 2:
                    continue
                res = vecm_shares(P, lags=1 if seg == "darkref" else None)
                if res is None:
                    continue
                for j, k in enumerate(P.columns):
                    rows.append(dict(ticker=tk, weekend=c.close_day, seg=seg, venue=k, is_lo=res["lo"][j], is_hi=res["hi"][j],
                                     is_mid=res["mid"][j], gg=res["gg"][j], ggneg=res["ggneg"], nven=P.shape[1], upd=upd[k], post=c.t_close > S.ENGINE_START))
            # noise: variance ratios over the dark segment on the 15-minute grid, the coarsest native bar, so that
            # venues with 5- and 15-minute bars are comparable; horizons one and three hours
            for seg in ("dark", "overnight", "premarket"):
                t0, t1 = segment_bounds(c, seg)
                sub = {k: (v[v.index > t0] if k == "stock" else v) for k, v in ser.items() if k != "futures" and (k != "stock" or seg == "premarket")}
                P, upd = on_grid(sub, t0, t1, GRID, min_updates=0.25)
                for k in P.columns:
                    p = P[k].values
                    vr_rows.append(dict(ticker=tk, weekend=c.close_day, seg=seg, venue=k, vr3=variance_ratio(p, 4), vr12=variance_ratio(p, 12),
                                        sd=np.std(np.diff(p)) * 1e4, upd=upd[k]))
            # fixed-composition systems, so that shares are comparable across token-weekends and segments
            for fseg, step in (("dark", GRID), ("overnight", GRID_FINE), ("premarket", GRID_FINE)):
                t0, t1 = segment_bounds(c, fseg)
                sub = {k: (v[v.index > t0] if k == "stock" else v) for k, v in ser.items() if k != "stock" or fseg == "premarket"}
                if fseg == "premarket":
                    t0 = t0 + pd.Timedelta(step)
                P, upd = on_grid(sub, t0, t1, step)
                for name, members in FIXED.items():
                    if all(m in P.columns for m in members):
                        res = vecm_shares(P[members])
                        if res is not None:
                            for j, k in enumerate(members):
                                rows.append(dict(ticker=tk, weekend=c.close_day, seg=f"fixed_{name}_{fseg}", venue=k, is_lo=res["lo"][j], is_hi=res["hi"][j],
                                                 is_mid=res["mid"][j], gg=res["gg"][j], ggneg=res["ggneg"], nven=len(members), upd=upd[k], post=c.t_close > S.ENGINE_START))
            # liquidity: Roll spreads by segment from the raw observations (trades or bars), not the grid
            for seg in SEGMENTS:
                t0, t1 = segment_bounds(c, seg)
                for k, s in ser.items():
                    if k == "futures" or (k == "stock" and seg != "premarket"):
                        continue
                    x = s[(s.index > t0) & (s.index <= t1)]
                    if len(x) >= 30:
                        roll_rows.append(dict(ticker=tk, weekend=c.close_day, seg=seg, venue=k, roll=roll_spread(np.log(x.values)), n=len(x)))
                for k, v in volume.get(tk, {}).items():
                    if k == "stock" or (k == "issuer" and c.t_close < S.ENGINE_START):
                        continue   # Yahoo's pre-market bars carry no volume
                    if k in ser or k == "issuer":
                        st = liq_stats(ser.get(k, v), v, t0, t1, k in BAR_VENUES)
                        if st is not None:
                            liq_rows.append(dict(ticker=tk, weekend=c.close_day, seg=seg, venue=k, usd_h=st[0], impact=st[1]))
            # permanent share of the weekend move: Cov(move, gap) / Var(move), at Sunday 18:00 and Monday 09:00
            gap = np.log(c.p_open / c.p_close)
            for k, s in ser.items():
                if k in ("stock", "futures"):
                    continue
                base = s[(s.index > c.t_close - pd.Timedelta("1h")) & (s.index <= c.t_close)]
                if base.empty:
                    continue
                for lab, hour in (("sunEighteen", ny(c.open_day - pd.Timedelta("1D"), 18)), ("monNine", ny(c.open_day, 9))):
                    w = s[(s.index > hour - pd.Timedelta("2h")) & (s.index <= hour)]
                    if len(w):
                        perm_rows.append(dict(ticker=tk, weekend=c.close_day, venue=k, at=lab, move=np.log(w.median() / base.median()), gap=gap))
        # weekday baseline: token venues against the underlying, regular hours, 5-minute grid, per day
        if "stock" in ser:
            st = ser["stock"]
            for day in pd.DatetimeIndex(st.index.tz_convert(S.NY).date).unique():
                day = pd.Timestamp(day)
                if day.dayofweek >= 5:
                    continue
                t0, t1 = ny(day, 9.5), ny(day, 16)
                for k, s_ in ser.items():
                    if k == "futures":
                        continue
                    x = s_[(s_.index > t0) & (s_.index <= t1)]
                    if len(x) >= 30:
                        roll_rows.append(dict(ticker=tk, weekend=day, seg="weekday", venue=k, roll=roll_spread(np.log(x.values)), n=len(x)))
                for k, v in volume.get(tk, {}).items():
                    if k in ser or k == "issuer":
                        st = liq_stats(ser.get(k, v), v, t0, t1, k in BAR_VENUES)
                        if st is not None:
                            liq_rows.append(dict(ticker=tk, weekend=day, seg="weekday", venue=k, usd_h=st[0], impact=st[1]))
                # weekday noise benchmark: the same 15-minute grid in regular hours, for the token venues and the underlying;
                # within-day paths are pooled by ISO week so that no return crosses the close
                Pw, _ = on_grid({k: v for k, v in ser.items() if k != "futures"}, t0, t1, GRID, min_updates=0.25)
                wk = pd.Timestamp(day).to_period("W").start_time
                for k in Pw.columns:
                    wk_paths.setdefault((tk, wk, k), []).append(Pw[k].values)
                P, upd = on_grid(ser, t0, t1, GRID_FINE, min_updates=0.25)
                if "stock" not in P or P.shape[1] < 2:
                    continue
                res = vecm_shares(P)
                if res is None:
                    continue
                for j, k in enumerate(P.columns):
                    rows.append(dict(ticker=tk, weekend=day, seg="weekday", venue=k, is_lo=res["lo"][j], is_hi=res["hi"][j],
                                     is_mid=res["mid"][j], gg=res["gg"][j], ggneg=res["ggneg"], nven=P.shape[1], upd=upd[k], post=True))
                # pairwise: the underlying against each token venue
                for k in P.columns:
                    if k == "stock":
                        continue
                    r2 = vecm_shares(P[["stock", k]])
                    if r2 is not None:
                        pair_rows.append(dict(ticker=tk, day=day, venue=k, stock_is=r2["mid"][0], stock_gg=r2["gg"][0], upd=upd[k]))

    # within-day returns are standardized by the venue's time-of-day volatility profile over all its days (the
    # overlapping estimator on a 26-return path under-weights the open and the close, so the U-shape alone would
    # pull the ratio below one); the profile is the mean absolute return per grid slot for the token and venue
    profile = {}
    for (tk, wk, k), paths in wk_paths.items():
        for p in paths:
            profile.setdefault((tk, k, len(p)), []).append(np.abs(np.diff(p)))
    profile = {key: np.mean(v, axis=0) for key, v in profile.items() if len(v) >= 5}
    for (tk, wk, k), paths in wk_paths.items():
        std_paths = []
        for p in paths:
            prof = profile.get((tk, k, len(p)))
            if prof is None or not np.all(prof > 0):
                continue
            std_paths.append(np.concatenate([[0.0], np.cumsum(np.diff(p) / prof * prof.mean())]))
        if len(std_paths) >= 3:
            r = np.concatenate([np.diff(p) for p in paths])
            vr_rows.append(dict(ticker=tk, weekend=wk, seg="weekday", venue=k, vr3=vr_pooled(std_paths, 4), vr12=vr_pooled(std_paths, 12), sd=np.std(r) * 1e4, upd=np.nan))
    # the estimators under a random walk on the same grids: one dark-window path of 184 fifteen-minute returns
    # (Friday 20:00 to Sunday 18:00) and five pooled within-day paths of 26
    # and at the overnight (32 returns) and pre-market (22) path lengths, where the estimator's median under a random
    # walk is well below one at three hours
    for k, lab in ((4, "Three"), (12, "Twelve")):
        one, pooled = vr_null(k, 184, 26, 5)
        macro(f"vrNullDark{lab}", f(one, 2)); macro(f"vrNullWeekday{lab}", f(pooled, 2))
        for n, slab in ((32, "Overnight"), (22, "Premarket")):
            if n >= 2 * k + 4:
                macro(f"vrNull{slab}{lab}", f(vr_null(k, n, 26, 5)[0], 2))
    R = pd.DataFrame(rows)
    R.to_csv(S.RES / "is_panel.csv.gz", index=False)
    VR = pd.DataFrame(vr_rows)
    VR.to_csv(S.RES / "vr_panel.csv.gz", index=False)
    RO = pd.DataFrame(roll_rows)
    LQ = pd.DataFrame(liq_rows)
    LQ.to_csv(S.RES / "liq_panel.csv.gz", index=False)
    PM = pd.DataFrame(perm_rows)
    PR = pd.DataFrame(pair_rows)
    if len(PR):
        g = PR.groupby("venue").agg(stock_is=("stock_is", "mean"), stock_gg=("stock_gg", "mean"), n=("stock_is", "size"), upd=("upd", "mean"))
        for v, r in g.iterrows():
            key = f"pair{''.join(p.capitalize() for p in v.split('_'))}"
            macro(key + "Stock", f(r.stock_is, 2)); macro(key + "StockGG", f(r.stock_gg, 2)); macro(key + "N", f"{int(r.n)}")
        tv = PR[PR.venue != "futures"]
        macro("pairStockMean", f(tv.stock_is.mean(), 2)); macro("pairStockMin", f(g.drop(index="futures", errors="ignore").stock_is.min(), 2)); macro("pairStockMax", f(g.stock_is.max(), 2))
        macro("pairN", f"{len(PR)}")

    # ---- information shares by venue and segment: mean over weekend-tokens, bootstrap over weekends
    def boot(x, by, n_boot=1000, seed=0):
        rng = np.random.default_rng(seed)
        w = x[by].unique()
        if len(w) < 3:
            return np.nan, np.nan
        g = x.groupby(by).is_mid.mean()
        draws = [g.loc[rng.choice(w, len(w))].mean() for _ in range(n_boot)]
        return np.percentile(draws, 2.5), np.percentile(draws, 97.5)

    order = ["issuer", "kraken", "bybit_x", "gate_x", "mexc_x", "gate_on", "mexc_on", "hl_perp", "dex", "futures", "stock"]
    segs = ["dark", "overnight", "premarket", "weekday"]   # Sunday 18--20 is too short for a VECM
    tab = {}
    for seg in segs:
        z = R[R.seg == seg]
        for v in order:
            y = z[z.venue == v]
            if len(y) < 5:
                continue
            lo, hi = boot(y, "weekend")
            # point estimate: mean over weekends of the weekend mean, the statistic the bootstrap resamples
            tab[(seg, v)] = (y.groupby("weekend").is_mid.mean().mean(), lo, hi, y.gg.mean(), len(y), y.weekend.nunique(), y.upd.mean(), y.is_lo.mean(), y.is_hi.mean())
    SEG_LABEL = {"dark": "Friday 20:00 to Sunday 18:00", "overnight": "Sunday 20:00 to Monday 04:00", "premarket": "Monday 04:00 to 09:30", "weekday": "Weekday regular hours, with the underlying"}
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Information shares by venue and segment: midpoint with 95\% interval, Hasbrouck bounds, Gonzalo--Granger weight, share of grid points with a new price, token-weekends and weekends.}",
             r"\label{tab:is}", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{lrccrrr}", r"\toprule",
             r"Venue & IS & 95\% interval & Bounds & GG & New & $n$ / wk \\", r"\midrule"]
    for seg in segs[:3]:   # the weekday full systems stay in the macros but not in the table
        lines.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{SEG_LABEL[seg]}}}}} \\")
        for v in order:
            if (seg, v) in tab:
                m, lo, hi, gg, n, nw, upd, blo, bhi = tab[(seg, v)]
                lines.append(f"{VENUE_LABEL[v]} & {f(m, 2)} & [{f(lo, 2)}, {f(hi, 2)}] & {f(blo, 2)}--{f(bhi, 2)} & {f(gg, 2)} & {f(100 * upd, 0)}\\% & {n} / {nw} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (S.RES / "tab_is.tex").write_text("\n".join(lines) + "\n")
    # fixed-composition systems
    def wmean(y):
        return y.groupby("weekend").is_mid.mean().mean()
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\caption{Information shares in systems of fixed composition: mean, 95\% interval, Hasbrouck bounds, Gonzalo--Granger weight, token-weekends.}",
             r"\label{tab:isfixed}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lrccrr}", r"\toprule",
             r"Venue & IS & 95\% interval & Bounds & GG & $n$ \\", r"\midrule"]
    FIXED_LABEL = {"xstocks": "xStocks venues", "ondo": "Ondo venues", "leaders": "Leading books, issuer and Kraken",
                   "perp": "Perpetual, leading books and Kraken", "perpx": "Perpetual and xStocks venues",
                   "etf": "Index ETFs with their futures", "stockpre": "Single stocks with the underlying's pre-market"}
    SEGL = {"dark": "Friday 20:00 to Sunday 18:00", "overnight": "Sunday 20:00 to Monday 04:00", "premarket": "Monday 04:00 to 09:30"}
    for name, members in FIXED.items():
        for fseg in ("dark", "overnight", "premarket"):
            if name in DARK_ONLY and fseg != "dark":
                continue
            if name == "perpx":  # macros only; the table shows the perpetual once
                z = R[R.seg == f"fixed_{name}_{fseg}"]
                for v in members:
                    y = z[z.venue == v]
                    if len(y) >= 5:
                        lo, hi = boot(y, "weekend")
                        key = f"isfix{name.capitalize()}{fseg.capitalize()}{''.join(p_.capitalize() for p_ in v.split('_'))}"
                        macro(key, f(wmean(y), 2)); macro(key + "Lo", f(lo, 2)); macro(key + "Hi", f(hi, 2)); macro(key + "N", f"{len(y)}")
                        macro(key + "NW", f"{y.weekend.nunique()}"); macro(key + "BLo", f(y.is_lo.mean(), 2)); macro(key + "BHi", f(y.is_hi.mean(), 2))
                continue
            if name == "etf" and fseg == "dark":
                continue
            if name == "stockpre" and fseg != "premarket":
                continue
            z = R[R.seg == f"fixed_{name}_{fseg}"]
            if z.empty or z.weekend.nunique() < 3:
                continue
            lines.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{FIXED_LABEL[name]}, {SEGL[fseg]}}}}} \\")
            for v in members:
                y = z[z.venue == v]
                if len(y) < 5:
                    continue
                lo, hi = boot(y, "weekend")
                m_ = wmean(y)
                lines.append(f"{VENUE_LABEL[v]} & {f(m_, 2)} & [{f(lo, 2)}, {f(hi, 2)}] & {f(y.is_lo.mean(), 2)}--{f(y.is_hi.mean(), 2)} & {f(y.gg.mean(), 2)} & {len(y)} \\\\")
                key = f"isfix{name.capitalize()}{fseg.capitalize()}{''.join(p_.capitalize() for p_ in v.split('_'))}"
                macro(key, f(m_, 2)); macro(key + "Lo", f(lo, 2)); macro(key + "Hi", f(hi, 2)); macro(key + "N", f"{len(y)}"); macro(key + "NW", f"{y.weekend.nunique()}")
                macro(key + "BLo", f(y.is_lo.mean(), 2)); macro(key + "BHi", f(y.is_hi.mean(), 2)); macro(key + "GG", f(y.gg.mean(), 2))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (S.RES / "tab_isfixed.tex").write_text("\n".join(lines) + "\n")
    # the xStocks system before and after June 2026: same composition, so the shift is not venue entry
    z = R[R.seg == "fixed_xstocks_dark"]
    for lab, w in (("Pre", ~z.post), ("Post", z.post)):
        for v in FIXED["xstocks"]:
            y = z[w & (z.venue == v)]
            if y.weekend.nunique() >= 3:
                macro(f"isfixXstocks{lab}{''.join(p_.capitalize() for p_ in v.split('_'))}", f(wmean(y), 2))
                macro(f"isfixXstocks{lab}{''.join(p_.capitalize() for p_ in v.split('_'))}NW", f"{y.weekend.nunique()}")
    for (seg, v), (m, lo, hi, gg, n, nw, upd, blo, bhi) in tab.items():
        key = f"is{seg.capitalize()}{''.join(p.capitalize() for p in v.split('_'))}"
        macro(key, f(m, 2)); macro(key + "Lo", f(lo, 2)); macro(key + "Hi", f(hi, 2)); macro(key + "GG", f(gg, 2))
        macro(key + "N", f"{n}"); macro(key + "NW", f"{nw}"); macro(key + "Upd", f(100 * upd, 0)); macro(key + "BLo", f(blo, 2)); macro(key + "BHi", f(bhi, 2))
    # robustness of the dark-window ranking: grid, period, token type
    z = R[R.seg == "dark"]
    z30 = R[R.seg == "dark30"]
    zref = R[R.seg == "darkref"]
    etf = z.ticker.isin(["SPY", "QQQ"])
    cols_r = [("All", z), ("Pre", z[~z.post]), ("Post", z[z.post]), ("30-min", z30), ("Refresh", zref), ("ETFs", z[etf]), ("Stocks", z[~etf])]
    macro("isRefreshN", f"{len(zref.groupby(['ticker', 'weekend']))}"); macro("isRefreshPoints", f(zref.upd.mean() * 184, 0))
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Dark-window information shares by sample and grid. Before June 2026 only Kraken, Bybit and MEXC price the tokens. Refresh: refresh-time sampling, a point whenever every venue in the system has posted a new price since the last one, so no price is carried forward. Columns average each venue over the systems it enters, so rows need not sum to one.}",
             r"\label{tab:isrob}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l" + "r" * len(cols_r) + "}", r"\toprule",
             "Venue & " + " & ".join(c_ for c_, _ in cols_r) + r" \\", r"\midrule"]
    for v in order:
        if not (z.venue == v).any():
            continue
        cells = []
        for c_, y in cols_r:
            yy = y[y.venue == v]
            m_ = yy.groupby("weekend").is_mid.mean().mean() if len(yy) >= 5 else np.nan
            cells.append(f(m_, 2) if len(yy) >= 5 else "--")
            if len(yy) >= 5:
                macro(f"isrob{''.join(w.capitalize() for w in c_.replace('-', ' ').replace('30', 'Thirty').split())}{''.join(p_.capitalize() for p_ in v.split('_'))}", f(m_, 2))
        lines.append(f"{VENUE_LABEL[v]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (S.RES / "tab_isrob.tex").write_text("\n".join(lines) + "\n")
    macro("isGGNegShare", f(100 * R.drop_duplicates(["ticker", "weekend", "seg"]).ggneg.mean(), 0))
    # leader by segment: venue with the highest mean IS
    for seg in segs:
        z = {v: t[0] for (s, v), t in tab.items() if s == seg}
        if z:
            lead = max(z, key=z.get)
            macro(f"isLead{seg.capitalize()}", VENUE_LABEL[lead]); macro(f"isLead{seg.capitalize()}Share", f(z[lead], 2))
    # issuer vs venues after the switch, dark segment
    z = R[(R.seg == "dark") & R.post]
    macro("isDarkPostN", f"{z.weekend.nunique()}")
    # weekday: underlying's share
    z = R[(R.seg == "weekday") & (R.venue == "stock")]
    macro("isWeekdayStock", f(z.is_mid.mean(), 2)); macro("isWeekdayStockN", f"{len(z)}")
    macro("isWeekdayStockMin", f(z.groupby("ticker").is_mid.mean().min(), 2)); macro("isWeekdayStockMax", f(z.groupby("ticker").is_mid.mean().max(), 2))

    # ---- efficiency: variance ratios by venue and segment (medians over token-weekends, token-weeks on weekdays)
    if len(VR):
        VSEG = [("dark", "Dark"), ("overnight", "Overnight"), ("premarket", "Premarket"), ("weekday", "Weekday")]
        G = {seg: VR[VR.seg == seg].groupby("venue").agg(vr3=("vr3", "median"), vr12=("vr12", "median"), sd=("sd", "median"), n=("vr3", "size"),
                                                          n12=("vr12", "count")) for seg, _ in VSEG}
        lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
                 r"\caption{Variance ratios of 15-minute returns at one and three hours by venue and segment: dark window, overnight session, pre-market and regular weekday hours. Medians over token-weekends, and over token-weeks on weekdays. The last row is the estimator's median under a random walk on each segment's path length; the overnight segment has 32 returns and the pre-market 22, so a ratio is read against its own null.}",
                 r"\label{tab:vr}", r"\begin{tabular}{lrrrrrrr}", r"\toprule",
                 r" & \multicolumn{4}{c}{One hour} & \multicolumn{3}{c}{Three hours} \\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}",
                 r"Venue & Dark & Night & Pre & Week & Dark & Night & Week \\", r"\midrule"]
        for v in order:
            if not any(v in G[seg].index for seg, _ in VSEG):
                continue
            key = f"vr{''.join(p.capitalize() for p in v.split('_'))}"
            cells = []
            for seg, lab in VSEG:
                if v in G[seg].index:
                    r = G[seg].loc[v]
                    cells.append(f(r.vr3, 2)); macro(key + lab + "Three", f(r.vr3, 2)); macro(key + lab + "N", f"{int(r.n)}")
                    macro(key + lab + "Twelve", f(r.vr12, 2)); macro(key + lab + "Sd", f(r.sd))
                else:
                    cells.append("--")
            for seg, lab in VSEG:
                if seg == "premarket":
                    continue
                cells.append(f(G[seg].loc[v].vr12, 2) if v in G[seg].index and G[seg].loc[v].n12 >= 5 else "--")
            lines.append(f"{VENUE_LABEL.get(v, 'Underlying')} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
        lines.append("Random walk, median & " + " & ".join(M.get(f"vrNull{s_}Three", "--") for s_ in ("Dark", "Overnight", "Premarket", "Weekday"))
                     + " & " + " & ".join(M.get(f"vrNull{s_}Twelve", "--") for s_ in ("Dark", "Overnight", "Weekday")) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (S.RES / "tab_vr.tex").write_text("\n".join(lines) + "\n")
        # the macros used in the text under their old names: dark-window and weekday values
        for v in order:
            key = f"vr{''.join(p.capitalize() for p in v.split('_'))}"
            if v in G["dark"].index:
                r = G["dark"].loc[v]; macro(key + "Three", f(r.vr3, 2)); macro(key + "Twelve", f(r.vr12, 2)); macro(key + "Sd", f(r.sd)); macro(key + "N", f"{int(r.n)}")
            if v in G["weekday"].index:
                r = G["weekday"].loc[v]; macro(key + "WkThree", f(r.vr3, 2)); macro(key + "WkTwelve", f(r.vr12, 2)); macro(key + "WkSd", f(r.sd)); macro(key + "WkN", f"{int(r.n)}")

    # ---- liquidity: Roll spreads, dollar volume per hour and price impact by venue and segment
    LSEG = [("dark", "Dark"), ("futures", "Sun 18--20"), ("overnight", "Overnight"), ("premarket", "Pre-market"), ("weekday", "Weekday")]
    def fimp(x):
        if not np.isfinite(x):
            return "--"
        return "$<$0.1" if x < 0.05 else f(x, 1)

    def words(k):
        """The same amount written out for the text."""
        if not np.isfinite(k):
            return "--"
        if k >= 1e6:
            return f"{k / 1e6:,.1f} billion"
        if k >= 1e3:
            return f"{k / 1e3:,.1f} million"
        return f"{k:,.0f} thousand"

    def money(k):
        """$ thousand per hour, with m and bn suffixes above a million and a billion."""
        if not np.isfinite(k):
            return "--"
        if k >= 1e6:
            return f"{k / 1e6:,.1f}bn"
        if k >= 1e3:
            return f"{k / 1e3:,.1f}m"
        if k < 10:
            return f"{k:.1f}"
        return f"{k:,.0f}"
    if len(RO) and len(LQ):
        g = RO.groupby(["venue", "seg"]).roll.median().unstack("seg")
        for v in g.index:
            for seg in list(SEGMENTS) + ["weekday"]:
                if seg in g.columns and np.isfinite(g.loc[v, seg]):
                    macro(f"roll{''.join(p.capitalize() for p in v.split('_'))}{seg.capitalize()}", f(g.loc[v, seg], 0))
        g.to_csv(S.RES / "roll_spreads.csv")
        # volume: dollars per hour summed over the tokens present, median over weekends (days), in $ thousand
        vol = LQ.groupby(["venue", "seg", "weekend"]).usd_h.sum().groupby(["venue", "seg"]).median().unstack("seg") / 1e3
        imp = LQ[LQ.impact.notna()].groupby(["venue", "seg"]).impact.median().unstack("seg")
        nimp = LQ[LQ.impact.notna()].groupby(["venue", "seg"]).impact.size().unstack("seg")
        for v in vol.index:
            kv = ''.join(p.capitalize() for p in v.split('_'))
            for seg, _ in LSEG:
                if seg in vol.columns and np.isfinite(vol.loc[v, seg]):
                    macro(f"vol{kv}{seg.capitalize()}", money(vol.loc[v, seg])); macro(f"vol{kv}{seg.capitalize()}Words", words(vol.loc[v, seg]))
                if v in imp.index and seg in imp.columns and np.isfinite(imp.loc[v, seg]) and nimp.loc[v, seg] >= 5:
                    macro(f"imp{kv}{seg.capitalize()}", fimp(imp.loc[v, seg]))
        books = [v for v in order if v not in ("issuer", "futures", "stock", "dex", "hl_perp")]   # the spot order books
        tot = LQ[LQ.venue.isin(books)].groupby(["seg", "weekend"]).usd_h.sum().groupby("seg").median() / 1e3
        for seg, _ in LSEG:
            if seg in tot.index:
                macro(f"volBooks{seg.capitalize()}", money(tot[seg])); macro(f"volBooks{seg.capitalize()}Words", words(tot[seg]))
        lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
                 r"\caption{Liquidity by venue and segment: Roll spread in bp, dollars traded per hour across the twelve tokens in \$ thousand (m: million, bn: billion), and price impact as absolute 15-minute return per \$10,000 traded, in bp. Medians over token-weekends and weekday token-days; a dash is no estimate or a Roll median of zero.}",
                 r"\label{tab:liq}", r"\begin{tabular}{lrrrrr}", r"\toprule",
                 "Venue & " + " & ".join(lab for _, lab in LSEG) + r" \\", r"\midrule"]
        # a Roll estimate of zero means a positive autocovariance, where the estimator is undefined: shown as a dash
        panels = [("Roll spread, bp", lambda v, seg: f(g.loc[v].get(seg, np.nan), 0) if v in g.index and g.loc[v].get(seg, 0) > 0 else "--"),
                  ("Volume per hour, \\$ thousand", lambda v, seg: money(vol.loc[v].get(seg, np.nan)) if v in vol.index else "--"),
                  ("Illiquidity, bp per \\$10,000 traded", lambda v, seg: fimp(imp.loc[v].get(seg, np.nan)) if v in imp.index and nimp.loc[v].get(seg, 0) >= 5 else "--")]
        for title, cell in panels:
            lines.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{title}}}}} \\")
            for v in order:
                if v == "futures" or (v == "issuer" and not title.startswith("Volume")):
                    continue
                if v not in g.index and v not in vol.index:
                    continue
                lines.append(f"{VENUE_LABEL.get(v, 'Underlying')} & " + " & ".join(cell(v, seg) for seg, _ in LSEG) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (S.RES / "tab_liq.tex").write_text("\n".join(lines) + "\n")

    # ---- permanent share of the weekend move, by venue, at Sunday 18:00 and Monday 09:00; also on the token-weekends
    # that Kraken, Bybit and the issuer all price, so the venues are compared on one sample
    if len(PM):
        key_cols = ["ticker", "weekend", "at"]
        have = {v: set(map(tuple, PM[PM.venue == v][key_cols].values)) for v in ("kraken", "bybit_x", "issuer")}
        common = set.intersection(*have.values())
        for v in ("kraken", "bybit_x", "issuer", "hl_perp", "dex", "mexc_on", "gate_x", "gate_on"):
            x = PM[(PM.venue == v) & PM[key_cols].apply(tuple, axis=1).isin(common)]
            for at in ("sunEighteen", "monNine"):
                y = x[x["at"] == at]
                if len(y) >= 10 and y.move.var() > 0:
                    k_ = f"permc{''.join(p_.capitalize() for p_ in v.split('_'))}{at[0].upper() + at[1:]}"
                    macro(k_, f(np.cov(y.move, y.gap)[0, 1] / y.move.var(), 2)); macro(k_ + "N", f"{len(y)}")
                    rng_ = np.random.default_rng(1); wk = y.weekend.unique(); dr = []
                    for _ in range(500):
                        yy = pd.concat([y[y.weekend == w_] for w_ in rng_.choice(wk, len(wk))])
                        dr.append(np.cov(yy.move, yy.gap)[0, 1] / yy.move.var() if yy.move.var() > 0 else np.nan)
                    macro(k_ + "Lo", f(np.nanpercentile(dr, 2.5), 2)); macro(k_ + "Hi", f(np.nanpercentile(dr, 97.5), 2)); macro(k_ + "NW", f"{len(wk)}")
        for (v, at), x in PM.groupby(["venue", "at"]):
            if len(x) >= 10 and x.move.var() > 0:
                share = np.cov(x.move, x.gap)[0, 1] / x.move.var()
                macro(f"perm{''.join(p.capitalize() for p in v.split('_'))}{at[0].upper() + at[1:]}", f(share, 2))
                macro(f"perm{''.join(p.capitalize() for p in v.split('_'))}{at[0].upper() + at[1:]}N", f"{len(x)}")

    # ---- figures: (a) information shares by segment for the main venues; (b) per-weekend IS of the leader vs activity
    import matplotlib.pyplot as plt
    import palette as Pl
    Pl.setup()
    main_v = [v for v in ("kraken", "bybit_x", "hl_perp", "issuer", "futures", "gate_on", "mexc_on", "dex") if any((s, v) in tab for s in segs[:3])]
    cols = {"kraken": Pl.AMBER, "bybit_x": Pl.SKY, "hl_perp": Pl.GREEN, "issuer": Pl.NAVY, "futures": Pl.INK, "gate_on": Pl.RED, "mexc_on": Pl.GREY, "dex": "#8c6d31"}
    fig, ax = plt.subplots(figsize=(Pl.COL_W, 1.9))
    xs = np.arange(3)
    w = 0.8 / max(1, len(main_v))
    for i, v in enumerate(main_v):
        m = [tab.get((s, v), (np.nan,) * 7)[0] for s in segs[:3]]
        lo = [tab.get((s, v), (np.nan,) * 7)[1] for s in segs[:3]]
        hi = [tab.get((s, v), (np.nan,) * 7)[2] for s in segs[:3]]
        m, lo, hi = map(np.array, (m, lo, hi))
        ax.bar(xs + (i - len(main_v) / 2 + 0.5) * w, m, width=w, color=cols.get(v, Pl.GREY), label=VENUE_LABEL[v])
        ax.errorbar(xs + (i - len(main_v) / 2 + 0.5) * w, m, yerr=[np.nan_to_num(m - lo), np.nan_to_num(hi - m)], fmt="none", ecolor=Pl.INK, elinewidth=0.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Fri 20 to Sun 18", "Sun 20 to Mon 4", "Mon 4 to 9:30"])
    ax.set_ylabel("Information share")
    ax.legend(ncol=4, fontsize=5.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=1.2, columnspacing=0.8)
    fig.savefig(S.RES / "fig_is_a.pdf")
    plt.close(fig)
    # (b) a venue's information share against how often it trades, dark segment, one point per venue-token-weekend
    z = R[R.seg == "dark"]
    fig, ax = plt.subplots(figsize=(Pl.COL_W, 1.7))
    for v in main_v:
        y = z[z.venue == v]
        if len(y):
            ax.scatter(100 * y.upd, y.is_mid, s=4, color=cols.get(v, Pl.GREY), label=VENUE_LABEL[v], alpha=0.7, lw=0)
    if len(z) > 10:
        b = np.polyfit(z.upd, z.is_mid, 1)
        xx = np.linspace(z.upd.min(), z.upd.max(), 10)
        ax.plot(100 * xx, np.polyval(b, xx), color=Pl.INK, lw=0.8)
        macro("isUpdSlope", f(b[0], 2)); macro("isUpdCorr", f(np.corrcoef(z.upd, z.is_mid)[0, 1], 2))
    ax.set_xlabel("Grid points with a new price (%)")
    ax.set_ylabel("Information share")
    fig.savefig(S.RES / "fig_is_b.pdf")
    plt.close(fig)

    (S.RES / "ds_numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")
    print(pd.DataFrame([(s, v, *t[:2], t[3], t[4], t[5]) for (s, v), t in tab.items()], columns=["seg", "venue", "IS", "lo", "GG", "n", "nw"]).round(2).to_string(index=False))
    if len(VR):
        print(VR.groupby(["seg", "venue"]).agg(vr3=("vr3", "median"), vr12=("vr12", "median"), sd=("sd", "median"), n=("vr3", "size")).round(2).to_string())
    if len(LQ):
        print((S.RES / "tab_liq.tex").read_text())
    if len(PM):
        print({k: v for k, v in M.items() if k.startswith("perm")})


if __name__ == "__main__":
    main()
