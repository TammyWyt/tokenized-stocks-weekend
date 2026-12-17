#!/usr/bin/env python3
"""
Additional checks on the paper's results. None of these numbers is in the submitted paper. Samples, windows and
definitions are the paper's unless a check says otherwise.

  units    USDT/USD in the dark window; Johansen rank tests; information shares with every price in USD and for the
           two USDT books alone
  btc      the three crypto-linked stocks against the nine others: tracking of bitcoin inside the dark window
  split    dark-window variance ratios and the part of the return that reverses, three against nine
  roll     Roll spreads, three against nine
  quiet    Kraken's Roll spread before and after the futures open on the same token-weekends, on weekends with little
           news and with much news, by three measures of the Nasdaq futures' move
  still    no trade, trade at an unchanged price, or a price change, by venue; and after large bitcoin moves
  common   variance ratios with every venue on the same token-weekends
  depth    what the swaps that closed pool deviations earned against the issuer's quote, a lower bound
  twostep  closes that follow an issuer trade within five blocks, against placebo times
  state    state-space model of the three xStocks books: random-walk price, autocorrelated noise and a delay per
           venue, with simulations of equal and unequal delays
  oos      the half-weight mark on the nine weekends after the paper's sample (data/rebuttal, fetch_rebuttal.py)
  match    the tokenization comparison with controls matched on pre-listing levels and trends

Output: results/rebuttal_checks.json. Usage: python3 rebuttal_checks.py CHECK [CHECK ...]
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd

import dex_analysis as X
import discovery_analysis as D
import stocks_analysis as S

warnings.filterwarnings("ignore")
REB = S.DATA / "rebuttal"
OUT = S.RES / "rebuttal_checks.json"
CRYPTO = ("COIN", "MSTR", "CRCL")
R = {}
rng = np.random.default_rng(0)


def put(k, v):
    R[k] = v
    print(k, v, flush=True)


def ci(g, stat=np.mean, reps=2000):
    """Point estimate and 95% interval from resampling weekends; g maps a weekend to an array of values."""
    ks = list(g)
    d = [stat(np.concatenate([g[ks[i]] for i in rng.integers(0, len(ks), len(ks))])) for _ in range(reps)]
    return [round(float(v), 3) for v in (stat(np.concatenate(list(g.values()))), np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5))]


def by_wk(x, col):
    return {w: g[col].dropna().values for w, g in x.groupby("weekend") if g[col].notna().any()}


def wkmean(x, col):
    """The paper's averaging for information shares: within weekends, then across them."""
    return {w: np.array([v.mean()]) for w, v in by_wk(x, col).items()}


def bars(p):
    c = pd.read_csv(p)
    return pd.Series(c.close.values, index=pd.to_datetime(c.t, unit="s", utc=True)).sort_index()


_cache = {}


def series():
    if "s" not in _cache:
        df = S.primary()
        mid = S.add_mid(df, S.half_spreads(df, "1min"))
        T = X.load()
        T = T[(T.chain == "eth") & T.quote_symbol.isin(["USDC", "USDT", "USDon"])]
        _cache["s"] = D.load_series(mid, S.kraken(), T)
        _cache["df"], _cache["T"] = df, T
    return _cache["s"]


def weekends(tk):
    cl = S.closures(S.stock_daily(tk))
    return cl[(cl.t_close >= S.ACT_START) & (cl.t_open <= S.SAMPLE_END) & ((cl.open_day - cl.close_day).dt.days == 3)]


# ------------------------------------------------------------------------------------------------ units
def units():
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    u = np.log(bars(REB / "usdt_usd.csv"))
    btc = np.log(bars(REB / "btc_usdt.csv"))
    ser = series()
    sysm = {"xstocks": ["kraken", "bybit_x", "mexc_x"], "leaders": ["bybit_x", "mexc_on", "kraken", "issuer"], "pair": ["bybit_x", "mexc_x"], "pairon": ["bybit_x", "mexc_on"]}
    rows, jo, base = [], [], []
    seen = set()
    for tk, s in ser.items():
        for _, c in weekends(tk).iterrows():
            t0, t1 = D.segment_bounds(c, "dark")
            P, _u = D.on_grid({k: v for k, v in s.items() if k != "stock"}, t0, t1, D.GRID)
            if P.empty:
                continue
            ug = u.reindex(u.index.union(P.index)).ffill().reindex(P.index)
            if c.close_day not in seen:
                seen.add(c.close_day)
                base.append(dict(weekend=c.close_day, level=abs(ug).median() * 1e4, sd15=ug.diff().std() * 1e4, rng=(ug.max() - ug.min()) * 1e4))
            for nm, ks in sysm.items():
                if not set(ks) <= set(P.columns):
                    continue
                Q = P[ks]
                QU = Q.copy()
                for k in ks:
                    if k in ("bybit_x", "mexc_x", "mexc_on"):
                        QU[k] = Q[k] + ug.values
                for lab, Z in (("asis", Q), ("usd", QU)):
                    r = D.vecm_shares(Z)
                    if r:
                        for j, k in enumerate(ks):
                            rows.append(dict(sys=nm, unit=lab, venue=k, ticker=tk, weekend=c.close_day, mid=r["mid"][j], lo=r["lo"][j], hi=r["hi"][j]))
                    if nm in ("xstocks", "leaders"):
                        try:
                            J = coint_johansen(Z.values, 0, 2)
                        except Exception:  # noqa: BLE001
                            continue
                        n = len(ks)
                        rank = 0
                        for i in range(n):
                            if J.lr1[i] > J.cvt[i, 1]:
                                rank += 1
                            else:
                                break
                        jo.append(dict(sys=nm, unit=lab, n=n, rank=rank, full=rank >= n - 1, weekend=c.close_day,
                                       tr=J.lr1[n - 2] / J.cvt[n - 2, 1]))
            if {"bybit_x", "kraken"} <= set(P.columns):
                b = (P.bybit_x - P.kraken)
                _cache.setdefault("bk", []).append(dict(weekend=c.close_day, sd=b.std() * 1e4, corr=np.corrcoef(P.bybit_x.diff().dropna(), ug.diff().dropna())[0, 1]))
    B = pd.DataFrame(base)
    put("usdt_median_abs_peg_bp", round(B.level.median(), 1)); put("usdt_sd15_bp", round(B.sd15.median(), 2)); put("usdt_range_over_dark_bp", round(B.rng.median(), 1))
    b = pd.DataFrame(_cache["bk"]); put("bybit_minus_kraken_sd_bp", round(b.sd.median(), 1)); put("corr_bybit_ret_usdt_ret", round(b["corr"].median(), 3))
    I = pd.DataFrame(rows)
    for (nm, un, v), x in I.groupby(["sys", "unit", "venue"]):
        put(f"is_{nm}_{un}_{v}", ci(wkmean(x, "mid")) + [round(x.lo.mean(), 2), round(x.hi.mean(), 2), len(x), x.weekend.nunique()])
    for nm, a, bb in (("xstocks", "bybit_x", "mexc_x"), ("leaders", "bybit_x", "mexc_on"), ("pair", "bybit_x", "mexc_x"), ("pairon", "bybit_x", "mexc_on")):
        for un in ("asis", "usd"):
            x = I[(I.sys == nm) & (I.unit == un)].pivot_table(index=["ticker", "weekend"], columns="venue", values="mid").reset_index()
            x["d"] = x[a] - x[bb]
            put(f"isdiff_{nm}_{un}_{a}_minus_{bb}", ci(wkmean(x, "d")))
    # the imposed vectors tested directly, and the same tests on simulated venues that are cointegrated by construction
    from statsmodels.tsa.stattools import adfuller
    import is_montecarlo as MC
    ad = []
    for tk, s in ser.items():
        for _, c in weekends(tk).iterrows():
            t0, t1 = D.segment_bounds(c, "dark")
            P, _u = D.on_grid({k: v for k, v in s.items() if k in ("bybit_x", "mexc_x", "mexc_on", "kraken", "issuer")}, t0, t1, D.GRID)
            if "bybit_x" not in P:
                continue
            for k in P.columns.drop("bybit_x"):
                ad.append(dict(venue=k, weekend=c.close_day, rej=float(adfuller((P[k] - P.bybit_x).values, maxlag=2, autolag=None)[1] < 0.05),
                               lev=float(adfuller(P[k].values, maxlag=2, autolag=None)[1] < 0.05)))
    ad = pd.DataFrame(ad)
    for k, x in ad.groupby("venue"):
        put(f"adf_{k}_minus_bybit", dict(spread_rejects_unit_root=round(x.rej.mean(), 3), level_rejects_unit_root=round(x.lev.mean(), 3), n=len(x)))
    sim = {"leaders": ([0.63, 1.0, 0.35, 0.40], [4, 4, 6, 6], 6, [0, 0, .5, .8]), "xstocks": ([0.35, 0.63, 1.0], [6, 4, 4], 6, [.5, 0, 0])}
    for nm, (lam, nb, sd, rh) in sim.items():
        rk = []
        for _ in range(300):
            Z = MC.simulate(lam, nb, sd, 185, rhos=rh)[0]
            Z = Z.values if hasattr(Z, "values") else np.asarray(Z)
            J_ = coint_johansen(Z, 0, 2); n = len(lam); rank = 0
            for i in range(n):
                if J_.lr1[i] > J_.cvt[i, 1]:
                    rank += 1
                else:
                    break
            rk.append(rank)
        put(f"johansen_sim_{nm}", dict(share_rank_at_least_K_minus_1=round(np.mean(np.array(rk) >= n - 1), 3), share_rank_full=round(np.mean(np.array(rk) == n), 3)))
    J = pd.DataFrame(jo)
    for (nm, un), x in J.groupby(["sys", "unit"]):
        put(f"johansen_{nm}_{un}", dict(n=len(x), share_rank_at_least_K_minus_1=round(x.full.mean(), 3), share_rank_exact=round((x["rank"] == x.n - 1).mean(), 3), share_rank_full=round((x["rank"] == x.n).mean(), 3)))


# ------------------------------------------------------------------------------------------------ btc
def btc():
    b = np.log(bars(REB / "btc_usdt.csv"))
    rows, wk = [], []
    for tk, s in series().items():
        for _, c in weekends(tk).iterrows():
            t0, t1 = D.segment_bounds(c, "dark")
            idx = pd.date_range(t0, t1, freq="1h", tz="UTC")
            bg = b.reindex(b.index.union(idx)).ffill().reindex(idx)
            P, _ = D.on_grid({k: v for k, v in s.items() if k in ("kraken", "bybit_x", "mexc_on", "mexc_x")}, t0, t1, "1h", min_updates=0.25)
            mv = []
            for k in P.columns:
                y, x = P[k].diff().dropna().values, bg.diff().dropna().values
                if y.std() == 0:
                    continue
                Z = np.c_[np.ones(len(x) - 1), x[1:], x[:-1]]
                co, *_ = np.linalg.lstsq(Z, y[1:], rcond=None)
                e = y[1:] - Z @ co
                rows.append(dict(ticker=tk, weekend=c.close_day, venue=k, beta=co[1] + co[2], r2=1 - e.var() / y[1:].var(), g="three" if tk in CRYPTO else "nine"))
                mv.append(P[k].iloc[-1] - P[k].iloc[0])
            if mv:
                sh = S.stock_hourly(tk).close; sh = sh[sh.index <= t0]
                wk.append(dict(ticker=tk, weekend=c.close_day, g="three" if tk in CRYPTO else "nine", mv=np.median(mv) * 1e4, btc=(bg.iloc[-1] - bg.iloc[0]) * 1e4,
                               gap=np.log(c.p_open / sh.iloc[-1]) * 1e4))
    A, W = pd.DataFrame(rows), pd.DataFrame(wk)
    for (g, v), x in A.groupby(["g", "venue"]):
        put(f"btc_{g}_{v}", dict(beta=round(x.beta.median(), 2), r2=ci(by_wk(x, "r2"), np.median), n=len(x)))
    for g, x in list(W.groupby("g")) + [("COIN", W[W.ticker == "COIN"]), ("MSTR", W[W.ticker == "MSTR"]), ("CRCL", W[W.ticker == "CRCL"])]:
        def r(a, b_):
            f = {w: q[[a, b_]].values for w, q in x.groupby("weekend")}
            return ci(f, lambda z: np.corrcoef(z[:, 0], z[:, 1])[0, 1])
        def sl(a, b_):
            f = {w: q[[a, b_]].values for w, q in x.groupby("weekend")}
            return ci(f, lambda z: np.cov(z.T)[0, 1] / z[:, 1].var(ddof=1))
        put(f"btcwk_{g}", dict(n=len(x), corr_move_btc=r("mv", "btc"), corr_gap_btc=r("gap", "btc"), corr_move_gap=r("mv", "gap"), slope_move_on_btc=sl("mv", "btc"), slope_gap_on_btc=sl("gap", "btc"),
                               sd_move=round(x.mv.std()), sd_gap=round(x.gap.std()), sd_btc=round(x.btc.std())))


def roll():
    """Dark-window Roll spread by group, the paper's estimator on each venue's trades or bars."""
    rows = []
    for tk, s in series().items():
        for _, c in weekends(tk).iterrows():
            t0, t1 = D.segment_bounds(c, "dark")
            for k in ("kraken", "bybit_x", "mexc_x", "mexc_on", "hl_perp"):
                if k in s:
                    x = s[k][(s[k].index > t0) & (s[k].index <= t1)]
                    r = D.roll_spread(np.log(x.values)) if len(x) > 21 else np.nan
                    rows.append(dict(venue=k, weekend=c.close_day, g="three" if tk in CRYPTO else "nine", r=r))
    Z = pd.DataFrame(rows).dropna()
    for (k, g), x in Z.groupby(["venue", "g"]):
        put(f"roll_{k}_{g}", ci(by_wk(x, "r"), np.median) + [len(x)])


def quiet():
    """Does the spread fall at the futures open when little news arrives? Kraken's trades, dark window against overnight
    session, token-weekends with at least 30 trades in both (the paper's minimum). News is the Nasdaq futures' move, split
    at its median over weekends: from Friday's last price to Monday 04:00 (net), the volatility of hourly returns from
    Sunday 18:00 (vol), and from Friday's last price to the first hour's close on Sunday (open)."""
    j = json.loads((S.DATA / "stocks" / "NQ=F_1h.json").read_text())["chart"]["result"][0]
    nq = np.log(pd.Series(j["indicators"]["quote"][0]["close"], index=pd.to_datetime(j["timestamp"], unit="s", utc=True)).dropna())
    kr, rows = S.kraken(), []
    for tk in D.TICKERS:
        if tk not in kr:
            continue
        s = kr[tk]["price"]
        for _, c in weekends(tk).iterrows():
            r = dict(ticker=tk, weekend=c.close_day)
            for seg in ("dark", "overnight"):
                t0, t1 = D.segment_bounds(c, seg)
                x = s[(s.index > t0) & (s.index <= t1)]
                r[seg] = D.roll_spread(np.log(x.values)) if len(x) >= 30 else np.nan
            fri = nq[nq.index <= D.ny(c.close_day, 16)]
            sun = nq[(nq.index >= D.ny(c.open_day - pd.Timedelta("1D"), 18)) & (nq.index < D.ny(c.open_day, 4))]
            if len(fri) and len(sun) >= 5:
                r.update(net=abs(sun.iloc[-1] - fri.iloc[-1]), vol=np.sqrt((sun.diff() ** 2).sum()), open=abs(sun.iloc[0] - fri.iloc[-1]))
            rows.append(r)
    Z = pd.DataFrame(rows).dropna(subset=["dark", "overnight"])
    Z["fall"] = Z.dark - Z.overnight

    def out(k, x):
        put(k, dict(dark=ci(by_wk(x, "dark"), np.median), overnight=ci(by_wk(x, "overnight"), np.median), fall=ci(by_wk(x, "fall"), np.median), n=len(x), weekends=x.weekend.nunique()))
    out("quiet_all", Z)
    for m in ("net", "vol", "open"):
        u = Z.drop_duplicates("weekend")[m].median()
        out(f"quiet_{m}_little", Z[Z[m] <= u]); out(f"quiet_{m}_much", Z[Z[m] > u])


# ------------------------------------------------------------------------------------------------ depth
def depth():
    import access_analysis as A
    series(); df = _cache["df"]
    T = X.load(); T = T[(T.chain == "eth") & T.quote_symbol.isin(["USDC", "USDT", "USDon"])].copy()
    eth = df[df.chain == "eth"]
    T["atomic"] = T.tx.str.lower().isin(set(eth.tx.str.lower()))
    g = A.gas_usd(T[T.atomic].tx, T[T.atomic].time)
    gm = g.median()
    put("gas_median", round(gm, 2)); put("gas_p90", round(g.quantile(.9), 2))
    tm = T[T.atomic].drop_duplicates("tx").set_index(T[T.atomic].drop_duplicates("tx").tx.str.lower()).time
    gd = pd.Series(g.values, index=pd.DatetimeIndex(tm.loc[g.index])).sort_index().resample("7D").median().ffill()
    J = X.band(df, T); J = J[J.chain == "eth"].reset_index(drop=True)
    J["depth"], J["profit"] = A.depth_to_band(J)
    J = J.sort_values(["pool", "block", "li"]).reset_index(drop=True)
    J["out"] = J.net > 0
    J["above"] = J.mid > J.mint
    fee = J.fee_bp / 1e4
    # each swap valued against the issuer's quote at the time, net of the pool fee the executed price already carries:
    # selling the token into a pool above the band after minting, or buying below it and redeeming
    J["ret"] = np.where(J.side == "sell", J.price / J.mint - 1, J.redeem / J.price - 1)
    J["earn"] = J.usd * J.ret
    rows = []
    # the paper's episodes: a run of out-of-band prices in a pool, closed by the next in-band swap within a day. A swap
    # counts as corrective if it trades toward the band from the price the previous swap left behind.
    for pool, x in J.groupby("pool", sort=False):
        v = x[["out", "above", "side", "earn", "usd", "time", "dark", "atomic", "profit", "liq", "ticker", "depth"]].to_dict("list")
        n, i = len(x), 0
        while i < n:
            if not v["out"][i]:
                i += 1; continue
            best = usd = 0.0; peak = v["profit"][i]; same = True; k = i + 1
            while k < n:
                last = v["out"][k] is False or not v["out"][k]
                if last and v["time"][k] - v["time"][k - 1] > pd.Timedelta("1D"):
                    break
                if v["side"][k] == ("sell" if v["above"][k - 1] else "buy"):
                    best = max(best, v["earn"][k]); usd += v["usd"][k]
                same &= v["liq"][k] == v["liq"][i]
                if last:
                    break
                peak = np.nanmax([peak, v["profit"][k]]); k += 1
            closed = k < n and not v["out"][k] and v["time"][k] - v["time"][k - 1] <= pd.Timedelta("1D")
            rows.append(dict(pool=pool, ticker=v["ticker"][i], t=v["time"][i], dark=v["dark"][i], closed=closed, real=best, best=best, usd=usd,
                             arb=bool(v["atomic"][k]) if closed else False, peak=peak, dep=v["depth"][i], same=same))
            i = max(k, i + 1)
    E = pd.DataFrame(rows); E["weekend"] = E.pool
    E["gasw"] = gd.reindex(gd.index.union(E.t.sort_values())).ffill().bfill().groupby(level=0).last().reindex(E.t).values
    for lab, e in (("all", E[~E.dark]), ("twelve", E[~E.dark & E.ticker.isin(D.TICKERS)])):
        c = e[e.closed]
        put(f"depth_{lab}", dict(episodes=len(e), closed=len(c), pools=c.pool.nunique(), peak_profit_med=round(c.peak.median(), 2), peak_above_gas=round((c.peak > gm).mean(), 3),
            realized_med=round(c.real.median(), 2), realized_above_gas=ci(by_wk(c.assign(z=(c.real > gm).astype(float)), "z")), best_single_swap_above_gas=ci(by_wk(c.assign(z=(c.best > gm).astype(float)), "z")),
            best_above_weekly_gas=round((c.best > c.gasw).mean(), 3), best_above_p90_gas=round((c.best > g.quantile(.9)).mean(), 3), same_liquidity_to_close=round(c.same.mean(), 3),
            peak_above_gas_same_liq=round((c[c.same].peak > gm).mean(), 3), closing_usd_med=round(c.usd.median()), depth_med=round(c.dep.median())))
        for nm, m in (("below", c.best <= c.gasw), ("1to10x", (c.best > c.gasw) & (c.best <= 10 * c.gasw)), ("over10x", c.best > 10 * c.gasw)):
            put(f"depth_{lab}_arbshare_{nm}", [round(100 * c[m].arb.mean(), 1), int(m.sum())])
        z = c[(c.best > 0)].copy(); z["lv"] = np.log10(z.best / z.gasw); z["a"] = z.arb.astype(float)
        def slope(q):
            y = q.a - q.groupby("ticker").a.transform("mean"); x_ = q.lv - q.groupby("ticker").lv.transform("mean")
            return (x_ * y).sum() / (x_ ** 2).sum()
        ps = z.pool.unique(); gp = {p: z[z.pool == p] for p in ps}
        bs = [slope(pd.concat([gp[p] for p in rng.choice(ps, len(ps))])) for _ in range(1000)]
        put(f"depth_{lab}_slope_pts_per_tenfold", [round(100 * slope(z), 1), round(100 * np.nanpercentile(bs, 2.5), 1), round(100 * np.nanpercentile(bs, 97.5), 1), len(z), len(ps)])


def twostep():
    """Closes of out-of-band episodes that are not atomic: how many follow an issuer trade in the same token within five
    blocks, against the same count at placebo blocks one hour and one day away from the close."""
    import access_analysis as A
    series(); df = _cache["df"]
    T = X.load(); T = T[(T.chain == "eth") & T.quote_symbol.isin(["USDC", "USDT", "USDon"])].copy()
    eth = df[df.chain == "eth"]; T["atomic"] = T.tx.str.lower().isin(set(eth.tx.str.lower()))
    J = X.band(df, T); J = J[J.chain == "eth"].reset_index(drop=True); J["depth"], J["profit"] = A.depth_to_band(J)
    E = A.episodes(J); e = E[~E.dark & E.closed]
    blk = {tk: np.sort(g.block.values) for tk, g in eth.groupby("ticker")}
    def near(tk, b):
        a = blk.get(tk); i = np.searchsorted(a, b - 5) if a is not None else 0
        return a is not None and i < len(a) and a[i] <= b
    def rate(x, sh):
        return np.mean([near(t, b + sh) for t, b in zip(x.ticker, x.close_block)])
    n = e[~e.closed_by_arb]
    put("twostep_closed", [len(e), len(n)]); put("twostep_atomic_share", round(e.closed_by_arb.mean(), 3))
    put("twostep_nonatomic_near_issuer", round(rate(n, 0), 3))
    pl = {k: round(rate(n, v), 3) for k, v in (("-1h", -300), ("+1h", 300), ("-1d", -7200), ("+1d", 7200), ("-7d", -50400), ("+7d", 50400))}
    put("twostep_placebo", pl)
    put("twostep_excess_share_of_all_closes", round((rate(n, 0) - np.mean([pl["-1h"], pl["+1h"]])) * len(n) / len(e), 3))


# ------------------------------------------------------------------------------------------------ still
def still():
    b = np.log(bars(REB / "btc_usdt.csv"))
    rows = []
    for tk, s in series().items():
        for _, c in weekends(tk).iterrows():
            t0, t1 = D.segment_bounds(c, "dark")
            idx = pd.date_range(t0, t1, freq=D.GRID, tz="UTC")
            bg = b.reindex(b.index.union(idx)).ffill().reindex(idx).diff().abs().values[1:] * 1e4
            for k in ("kraken", "bybit_x", "mexc_x", "mexc_on", "issuer"):
                if k not in s:
                    continue
                x = s[k][(s[k].index > t0) & (s[k].index <= t1)]
                if len(x) < 8:
                    continue
                cnt = x.groupby(x.index.ceil(D.GRID)).size().reindex(idx).fillna(0).values[1:]
                y = s[k][(s[k].index > t0 - pd.Timedelta("3D")) & (s[k].index <= t1)]
                g = y.reindex(y.index.union(idx)).ffill().reindex(idx).values
                ch = np.diff(g) != 0
                for i in range(len(cnt)):
                    rows.append((tk, c.close_day, k, cnt[i] > 0, ch[i], bg[i]))
    Z = pd.DataFrame(rows, columns=["ticker", "weekend", "venue", "traded", "changed", "btc"])
    Z["g"] = np.where(Z.ticker.isin(CRYPTO), "three", "nine")
    hot = Z.btc >= Z.drop_duplicates(["weekend", "btc"]).btc.quantile(0.9)
    put("still_btc_threshold_bp", round(Z[hot].btc.min(), 1))
    def line(x):
        return dict(no_trade=round(100 * (~x.traded).mean(), 1), same_price=round(100 * (x.traded & ~x.changed).mean(), 1), changed=round(100 * (x.traded & x.changed).mean(), 1), n=len(x))
    for k, x in Z.groupby("venue"):
        put(f"still_{k}", line(x))
        for g in ("nine", "three"):
            w = x.g == g
            put(f"still_{k}_{g}_calm", line(x[w & ~hot])); put(f"still_{k}_{g}_btcmove", line(x[w & hot]))


# ------------------------------------------------------------------------------------------------ common
def common():
    V = pd.read_csv(S.RES / "vr_panel.csv.gz"); V = V[V.seg == "dark"]
    for lab, vs in (("four_spot", ["kraken", "bybit_x", "mexc_x", "mexc_on"]), ("spot_and_issuer", ["kraken", "bybit_x", "mexc_on", "issuer"]), ("with_perp", ["kraken", "bybit_x", "mexc_x", "mexc_on", "hl_perp"])):
        p = V[V.venue.isin(vs)].pivot_table(index=["ticker", "weekend"], columns="venue", values="vr12").dropna()
        if len(vs) == len(p.columns):
            q = p.reset_index()
            put(f"common_vr_{lab}", {v: ci(by_wk(q, v), np.median) for v in vs} | dict(token_weekends=len(p), weekends=q.weekend.nunique()))


def split():
    """Difference in the dark-window three-hour variance ratio, crypto-linked minus other tokens, same hours and weekends."""
    V = pd.read_csv(S.RES / "vr_panel.csv.gz"); V = V[(V.seg == "dark")]; V["three"] = V.ticker.isin(CRYPTO)
    for v in ("bybit_x", "kraken", "mexc_x", "mexc_on", "issuer"):
        x = V[V.venue == v].dropna(subset=["vr12"])
        f = {w: np.c_[q.vr12, q.three.astype(float)] for w, q in x.groupby("weekend")}
        put(f"split_vr12_{v}", dict(nine=round(x[~x.three].vr12.median(), 2), three=round(x[x.three].vr12.median(), 2), diff=ci(f, lambda a: np.median(a[a[:, 1] == 1, 0]) - np.median(a[a[:, 1] == 0, 0])), n=[int((~x.three).sum()), int(x.three.sum())]))
        # the ratio's numerator: transitory sd per fifteen minutes, sd * sqrt(1 - ratio), and the permanent remainder
        x = x.assign(tr=x.sd * np.sqrt((1 - x.vr12).clip(lower=0)), pe=x.sd * np.sqrt(x.vr12.clip(0, 1)))
        f = {w: np.c_[q.tr, q.three.astype(float)] for w, q in x.groupby("weekend")}
        put(f"split_noise_{v}", dict(total_sd=[round(x[~x.three].sd.median(), 1), round(x[x.three].sd.median(), 1)], transitory_sd=[round(x[~x.three].tr.median(), 1), round(x[x.three].tr.median(), 1)],
            permanent_sd=[round(x[~x.three].pe.median(), 1), round(x[x.three].pe.median(), 1)], transitory_diff=ci(f, lambda a: np.median(a[a[:, 1] == 1, 0]) - np.median(a[a[:, 1] == 0, 0]))))


# ------------------------------------------------------------------------------------------------ state
KALMAN_C = r"""
#include <math.h>
/* states: m_t, m_{t-1}, s_1..s_K (AR(1) venue noise). y[t*K+k] in bp, NaN when the venue does not post.
   p = {log sd of dm, log sd s_k, atanh rho_k, logit theta_k, offsets}. A venue's post is
   a_k + (1-theta_k) m_t + theta_k m_{t-1} + s_k. */
double nll(const double *p, const double *y, int T, int K) {
  int n = 2 + K; double x[8] = {0}, P[8][8] = {{0}}, L = 0;
  double q = exp(2 * p[0]), rho[6], v[6], th[6], a[6];
  for (int k = 0; k < K; k++) { v[k] = exp(2 * p[1 + k]); rho[k] = tanh(p[1 + K + k]); th[k] = 1 / (1 + exp(-p[1 + 2 * K + k])); a[k] = p[1 + 3 * K + k]; }
  P[0][0] = P[1][1] = P[0][1] = P[1][0] = 1e4; for (int k = 0; k < K; k++) P[2 + k][2 + k] = v[k];
  for (int t = 0; t < T; t++) {
    double m = x[0]; x[1] = m; double c[8];
    for (int j = 0; j < n; j++) c[j] = P[0][j];
    for (int j = 0; j < n; j++) { P[1][j] = c[j]; P[j][1] = c[j]; }
    P[1][1] = c[0]; P[0][1] = P[1][0] = c[0]; P[0][0] = c[0] + q;
    for (int k = 0; k < K; k++) { int i = 2 + k; x[i] *= rho[k]; for (int j = 0; j < n; j++) { P[i][j] *= rho[k]; } for (int j = 0; j < n; j++) { P[j][i] *= rho[k]; } P[i][i] += v[k] * (1 - rho[k] * rho[k]); }
    for (int k = 0; k < K; k++) { double o = y[t * K + k]; if (isnan(o)) continue;
      double h[8] = {0}, Ph[8]; h[0] = 1 - th[k]; h[1] = th[k]; h[2 + k] = 1; double F = 0.01, e = o - a[k];
      for (int i = 0; i < n; i++) { Ph[i] = 0; for (int j = 0; j < n; j++) Ph[i] += P[i][j] * h[j]; e -= h[i] * x[i]; }
      for (int i = 0; i < n; i++) F += h[i] * Ph[i];
      L += 0.5 * (log(F) + e * e / F);
      for (int i = 0; i < n; i++) { x[i] += Ph[i] * e / F; for (int j = 0; j < n; j++) P[i][j] -= Ph[i] * Ph[j] / F; } } }
  return L; }
"""


def state():
    """State-space model at posting times for the three books of one issuer's tokens (Backed's xStocks): a random-walk
    efficient price, AR(1) noise per venue, and a delay theta, the share of the latest 15-minute innovation a venue's
    posts show one interval late. A venue enters only when it posts, so posting (freshness), delay (information) and
    noise are three separate parameters. Validated on simulated paths of the same design before use."""
    import ctypes, subprocess, tempfile
    from scipy.optimize import minimize
    tmp = tempfile.mkdtemp()
    open(tmp + "/k.c", "w").write(KALMAN_C)
    subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", tmp + "/k.so", tmp + "/k.c", "-lm"], check=True)
    lib = ctypes.CDLL(tmp + "/k.so"); lib.nll.restype = ctypes.c_double
    dp = ctypes.POINTER(ctypes.c_double)
    K = 3
    def fit(Y):
        Y = np.ascontiguousarray(Y, dtype=float); off = np.nanmedian(Y, axis=0); best = None
        def g(p):
            p = np.ascontiguousarray(p, dtype=float)
            pen = 0.02 * np.sum(p[4:10] ** 2) + 0.002 * np.sum((p[1:4] - 2) ** 2)
            v = lib.nll(p.ctypes.data_as(dp), Y.ctypes.data_as(dp), len(Y), K)
            return (v if np.isfinite(v) else 1e9) + pen
        for th0 in (-2.0, 0.0):
            x0 = np.r_[np.log(8), np.log([8, 8, 8]), [0.5] * 3, [th0] * 3, off]
            o = minimize(g, x0, method="L-BFGS-B", bounds=[(-1, 5)] + [(-2, 6)] * 3 + [(-0.5, 3)] * 3 + [(-5, 5)] * 3 + [(None, None)] * 3, options=dict(maxiter=300))
            if best is None or o.fun < best.fun:
                best = o
        p = best.x
        return dict(sm=np.exp(p[0]), **{f"n{k}": np.exp(p[1 + k]) for k in range(K)}, **{f"r{k}": np.tanh(p[4 + k]) for k in range(K)}, **{f"th{k}": 1 / (1 + np.exp(-p[7 + k])) for k in range(K)})
    vs = ["bybit_x", "mexc_x", "kraken"]
    # recovery: posting rates of the data, Bybit leads or nobody does
    T_, lam = 184, [0.60, 1.0, 0.35]
    for nm, th in (("nolead", [0, 0, 0]), ("bybitleads", [0, 0.5, 0.5])):
        F_ = []
        for _ in range(100):
            m = np.cumsum(rng.standard_normal(T_ + 1) * 8)
            Y = np.full((T_, K), np.nan)
            for k, (sd, rh) in enumerate(((6, .3), (8, .5), (10, .5))):
                e = np.empty(T_); e[0] = rng.standard_normal() * sd
                for t in range(1, T_):
                    e[t] = rh * e[t - 1] + rng.standard_normal() * sd * np.sqrt(1 - rh ** 2)
                o = rng.random(T_) < lam[k]; Y[o, k] = ((1 - th[k]) * m[1:] + th[k] * m[:-1] + e)[o]
            F_.append(fit(Y))
        F_ = pd.DataFrame(F_)
        put(f"state_sim_{nm}", {c: round(float(F_[c].median()), 2) for c in F_} | dict(diff_mexc_bybit=round(float((F_.th1 - F_.th0).mean()), 2), sd=round(float((F_.th1 - F_.th0).std()), 2)))
    rows = []
    for tk, s in series().items():
        if not set(vs) <= set(s):
            continue
        for _, c in weekends(tk).iterrows():
            t0, t1 = D.segment_bounds(c, "dark")
            idx = pd.date_range(t0, t1, freq=D.GRID, tz="UTC")[1:]
            Y = np.array([np.log(x.groupby(x.index.ceil(D.GRID)).last()).reindex(idx).values for x in (s[k][(s[k].index > t0) & (s[k].index <= t1)] for k in vs)]).T * 1e4
            cnt = np.isfinite(Y).sum(0)
            if cnt.min() < 0.15 * len(idx):
                continue
            r = fit(Y - np.nanmedian(Y[:, 0]))
            rows.append(dict(ticker=tk, weekend=c.close_day, **r, **{f"f{k}": cnt[k] / len(idx) for k in range(K)}))
    Z = pd.DataFrame(rows); Z.to_csv(S.RES / "rebuttal_state_panel.csv.gz", index=False)
    put("state_n", [len(Z), Z.weekend.nunique()]); put("state_permanent_sd_bp", ci(by_wk(Z, "sm"), np.median))
    for k, v in enumerate(vs):
        put(f"state_{v}", dict(posting=ci(by_wk(Z, f"f{k}"), np.mean), noise_bp=ci(by_wk(Z, f"n{k}"), np.median), delay=ci(by_wk(Z, f"th{k}"), np.mean)))
    for k, v in ((1, "mexc_x"), (2, "kraken")):
        Z["d"] = Z[f"th{k}"] - Z.th0; put(f"state_delay_{v}_minus_bybit", ci(by_wk(Z, "d"), np.mean))
        Z["d"] = Z[f"n{k}"] - Z.n0; put(f"state_noise_{v}_minus_bybit", ci(by_wk(Z, "d"), np.median))
    # no-leader null: every token-weekend simulated at its own fitted noise and posting with one delay common to the books
    nul = []
    for rep in range(12):
        d1, d2 = [], []
        for _, r in Z.iterrows():
            th = (r.th0 + r.th1 + r.th2) / 3
            m = np.cumsum(rng.standard_normal(T_ + 1) * r.sm); Y = np.full((T_, K), np.nan)
            for k in range(K):
                sd, rh = r[f"n{k}"], r[f"r{k}"]; e = np.empty(T_); e[0] = rng.standard_normal() * sd
                for t in range(1, T_):
                    e[t] = rh * e[t - 1] + rng.standard_normal() * sd * np.sqrt(1 - rh ** 2)
                o = rng.random(T_) < r[f"f{k}"]; Y[o, k] = ((1 - th) * m[1:] + th * m[:-1] + e)[o]
            if np.isfinite(Y).sum(0).min() < 10:
                continue
            q = fit(Y); d1.append(q["th1"] - q["th0"]); d2.append(q["th2"] - q["th0"])
        nul.append((np.mean(d1), np.mean(d2)))
    nul = np.array(nul)
    put("state_null_delay_minus_bybit", dict(mexc_x=[round(float(nul[:, 0].mean()), 3), round(float(nul[:, 0].std()), 3), round(float(nul[:, 0].max()), 3)], kraken=[round(float(nul[:, 1].mean()), 3), round(float(nul[:, 1].std()), 3), round(float(nul[:, 1].max()), 3)], reps=len(nul)))


# ------------------------------------------------------------------------------------------------ oos
def oos():
    data0 = S.DATA
    ser = {}
    for tk in D.TICKERS:
        d = {}
        p = REB / "kraken" / f"{tk}xUSD.csv"
        if p.exists():
            k = pd.read_csv(p, header=None, names=["t", "price", "v", "side", "o"])
            x = pd.Series(k.price.values, index=pd.to_datetime(k.t, unit="s", utc=True)).sort_index()
            d["kraken"] = x[~x.index.duplicated(keep="last")]
        for v in ("bybit_x", "mexc_x", "mexc_on"):
            p = REB / "venues5m" / v / f"{tk}.csv"
            if p.exists():
                c = pd.read_csv(p); c = c[c.qv > 0]
                d[v] = pd.Series(c.close.values, index=pd.to_datetime(c.t, unit="s", utc=True))
        ser[tk] = d
    S.DATA = REB
    H = [("satTwelve", "sat", 12), ("sunTwelve", "sun", 12), ("sunSeventeen", "sun", 17), ("sunNineteen", "sun", 19), ("sunTwentytwo", "sun", 22), ("monEight", "mon", 8)]
    rows, vr = [], []
    for tk, s in ser.items():
        cl = S.closures(S.stock_daily(tk))
        cl = cl[(cl.close_day >= "2026-10-16") & (cl.open_day <= "2026-12-14") & ((cl.open_day - cl.close_day).dt.days == 3)]
        sh = S.stock_hourly(tk).close
        for _, c in cl.iterrows():
            tb = D.ny(c.close_day, 20)
            x = sh[sh.index <= tb]
            p20 = x.iloc[-1]
            gap = np.log(c.p_open / p20)
            for lab, day, hour in H:
                h = D.ny({"sat": c.close_day + pd.Timedelta("1D"), "sun": c.open_day - pd.Timedelta("1D"), "mon": c.open_day}[day], hour)
                m = []
                for k, v in s.items():
                    b = v[(v.index > tb - pd.Timedelta("1h")) & (v.index <= tb)]
                    w = v[(v.index > h - pd.Timedelta("2h")) & (v.index <= h)]
                    if len(b) and len(w):
                        w3 = w[w.index > h - pd.Timedelta("30min")]
                        m.append(np.log((w3.median() if len(w3) else w.iloc[-1]) / b.median()))
                if len(m) >= 2:
                    by = np.nan
                    if "bybit_x" in s:
                        v = s["bybit_x"]; b = v[(v.index > tb - pd.Timedelta("1h")) & (v.index <= tb)]; w = v[(v.index > h - pd.Timedelta("2h")) & (v.index <= h)]
                        if len(b) and len(w):
                            w3 = w[w.index > h - pd.Timedelta("30min")]; by = np.log((w3.median() if len(w3) else w.iloc[-1]) / b.median()) * 1e4
                    rows.append(dict(by=by, ticker=tk, weekend=c.close_day, hour=lab, gap=gap * 1e4, mv=np.median(m) * 1e4, gapc=np.log(c.p_open / c.p_close) * 1e4, g="three" if tk in CRYPTO else "nine"))
            t0, t1 = D.segment_bounds(c, "dark")
            P, _ = D.on_grid(s, t0, t1, D.GRID, min_updates=0.25)
            for k in P.columns:
                vr.append(dict(ticker=tk, weekend=c.close_day, venue=k, vr12=D.variance_ratio(P[k].values, 12)))
    S.DATA = data0
    Z, V = pd.DataFrame(rows), pd.DataFrame(vr)
    Z.to_csv(S.RES / "rebuttal_oos_panel.csv.gz", index=False)
    put("oos_weekends", sorted(str(w.date()) for w in Z.weekend.unique()))
    nt = 0; ps = []
    from scipy import stats
    for g in ("nine", "three"):
        for lab, _, _ in H:
            x = Z[(Z.g == g) & (Z.hour == lab)]
            e0, e1, e2 = x.gap ** 2, (x.gap - .5 * x.mv) ** 2, (x.gap - x.mv) ** 2
            f = {w: np.c_[e0[q.index], e1[q.index], e2[q.index]] for w, q in x.groupby("weekend")}
            half = ci(f, lambda z: np.sqrt(z[:, 1].mean()) - np.sqrt(z[:, 0].mean())); raw = ci(f, lambda z: np.sqrt(z[:, 2].mean()) - np.sqrt(z[:, 0].mean()))
            d = np.array([(v[:, 1] - v[:, 0]).mean() for v in f.values()]); n = len(d)
            t = d.mean() / (d.std(ddof=1) / np.sqrt(n)); p = 2 * stats.t.sf(abs(t), n - 1); ps.append((p, g, lab))
            fk = {w: q[["mv", "gap"]].values for w, q in x.groupby("weekend")}
            kap = ci(fk, lambda z: np.cov(z.T)[0, 1] / z[:, 1].var(ddof=1))
            put(f"oos_{g}_{lab}", dict(n=len(x), wk=n, rmse_friday20=round(np.sqrt(e0.mean())), half_minus_friday=half, raw_minus_friday=raw, p=round(p, 3), capture=kap))
    ps.sort(); m = len(ps); run = 0
    for i, (p, g, lab) in enumerate(ps):
        run = max(run, min(1, (m - i) * p)); put(f"oos_holm_{g}_{lab}", round(run, 3))
    # the rule as submitted: half of Bybit's move from Friday 20:00, the seven single stocks of the paper's Bybit sample
    ph = []
    for tag, z in (("all", Z), ("exNov20", Z[Z.weekend != pd.Timestamp("2026-11-20")])):
        for lab, _, _ in H:
            x = z[(z.hour == lab) & z.ticker.isin(["AMZN", "COIN", "CRCL", "GOOGL", "META", "NVDA", "TSLA"])].dropna(subset=["by"])
            f = {w: np.c_[q.gap, q.by] for w, q in x.groupby("weekend")}
            d = np.array([(np.abs(a[:, 0] - .5 * a[:, 1]) - np.abs(a[:, 0])).mean() for a in f.values()]); n = len(d)
            pv = 2 * stats.t.sf(abs(d.mean() / (d.std(ddof=1) / np.sqrt(n))), n - 1)
            if tag == "all":
                ph.append((pv, lab))
            put(f"oosbybit_{tag}_{lab}", dict(n=len(x), wk=n, mae_friday20=round(x.gap.abs().mean()), mae_half=ci(f, lambda a: (np.abs(a[:, 0] - .5 * a[:, 1]) - np.abs(a[:, 0])).mean()),
                rmse_half=ci(f, lambda a: np.sqrt(((a[:, 0] - .5 * a[:, 1]) ** 2).mean()) - np.sqrt((a[:, 0] ** 2).mean())), better_weekends=int((d < 0).sum()), p_mae=round(float(pv), 3)))
    ph.sort(); run = 0
    for i, (pv, lab) in enumerate(ph):
        run = max(run, min(1, (len(ph) - i) * pv)); put(f"oosbybit_holm_{lab}", round(float(run), 3))
    # the weekend of 20 November holds a market-wide jump after 09:00 on Monday (NVDA +26% from Friday 20:00, on the
    # stock and on every token book alike); the same scores without it, and in absolute error
    for tag, z in (("all", Z), ("exNov20", Z[Z.weekend != pd.Timestamp("2026-11-20")])):
        for g in ("nine", "three"):
            for lab, _, _ in H:
                x = z[(z.g == g) & (z.hour == lab)]
                f = {w: np.c_[q.gap, q.mv] for w, q in x.groupby("weekend")}
                put(f"oos2_{tag}_{g}_{lab}", dict(n=len(x), mae_friday20=round(x.gap.abs().mean()), mae_half=ci(f, lambda a: (np.abs(a[:, 0] - .5 * a[:, 1]) - np.abs(a[:, 0])).mean()),
                    mae_raw=ci(f, lambda a: (np.abs(a[:, 0] - a[:, 1]) - np.abs(a[:, 0])).mean()), rmse_friday20=round(np.sqrt((x.gap ** 2).mean())),
                    rmse_half=ci(f, lambda a: np.sqrt(((a[:, 0] - .5 * a[:, 1]) ** 2).mean()) - np.sqrt((a[:, 0] ** 2).mean())),
                    rmse_raw=ci(f, lambda a: np.sqrt(((a[:, 0] - a[:, 1]) ** 2).mean()) - np.sqrt((a[:, 0] ** 2).mean())), capture=ci(f, lambda a: np.cov(a.T)[0, 1] / a[:, 0].var(ddof=1)),
                    wins=int(sum((np.abs(a[:, 0] - .5 * a[:, 1]) - np.abs(a[:, 0])).mean() < 0 for a in f.values()))))
    for g in ("nine", "three"):
        x = Z[(Z.g == g)].drop_duplicates(["ticker", "weekend"])
        ls = lambda h: (np.clip(-x.gapc - h, 0, None)).mean()
        put(f"oos_loss_{g}", dict(el_2pct_bp=round(ls(200), 1), hair_for_1bp=round(next(h for h in np.arange(0, 3000, 5) if ls(h) < 1) / 100, 1)))
        put(f"oos_breach2pct_{g}", dict(two_sided=round(100 * (x.gapc.abs() > 200).mean(), 1), down=round(100 * (x.gapc < -200).mean(), 1), n=len(x)))
    for k, x in V.groupby("venue"):
        put(f"oos_vr12_{k}", ci(by_wk(x, "vr12"), np.median) + [len(x)])


# ------------------------------------------------------------------------------------------------ match
def match():
    import pyfixest as pf
    import tokenization_did as T
    tok = T.tokenized(); p, *_ = T.panel(tok, T.controls(tok))
    never = p[~p.treated]
    parts = []; k = 0
    for c, g in p[p.treated].groupby("cohort"):
        tw = g.tweek.min()
        lo, hi = tw - pd.Timedelta(weeks=52), tw + pd.Timedelta(weeks=64)
        def prof(z):
            z = z[(z.week >= lo) & (z.week < tw)].copy(); z["q"] = (z.week - tw).dt.days // 91
            return z.groupby(["t", "q"]).gap_abs.mean().unstack()
        a, b = prof(g), prof(never)
        qs = [q for q in a.columns if q in b.columns and a[q].notna().mean() > .8]
        a, b = a[qs].dropna(), b[qs].dropna()
        if a.empty or len(qs) < 2:
            continue
        for t, r in a.iterrows():
            d = ((b - r) ** 2).sum(axis=1) ** .5
            for m in d.nsmallest(3).index:
                for who, w in ((t, 1.0), (m, 1.0 / 3)):
                    if who == t and m != d.nsmallest(3).index[0]:
                        continue
                    z = p[(p.t == who) & (p.week >= lo) & (p.week <= hi)].copy()
                    z["w"] = w; z["grp"] = f"{k}"; z["unit"] = f"{k}_{who}"; z["D"] = int(who == t); z["post2"] = ((z.week >= g[g.t == t].tweek.iloc[0]) & (who == t)).astype(int)
                    z["sw"] = f"{c}_" + z.week.astype(str); z["eb"] = ((z.week - tw).dt.days // 91).clip(-4, 4); parts.append(z)
            k += 1
    Z = pd.concat(parts, ignore_index=True)
    put("match_treated", k); put("match_controls_used", int(Z[Z.D == 0].t.nunique()))
    for y in ("gap_abs", "on_share"):
        f = pf.feols(f"{y} ~ post2 | unit + sw", data=Z, vcov={"CRV1": "sid"}, weights="w")
        put(f"match_{y}", dict(b=round(float(f.coef()["post2"]), 2), se=round(float(f.se()["post2"]), 2), mean_pre=round(float(Z[(Z.D == 1) & (Z.post2 == 0)][y].mean()), 1)))
        names = []
        for e in range(-4, 5):
            if e != -1:
                n = f"e{e + 4}"; Z[n] = ((Z.D == 1) & (Z.eb == e)).astype(int); names.append((e, n))
        f = pf.feols(f"{y} ~ {' + '.join(n for _, n in names)} | unit + sw", data=Z, vcov={"CRV1": "sid"}, weights="w")
        w = f.wald_test(R=np.eye(len(names))[[i for i, (e, _) in enumerate(names) if e < -1]])
        put(f"match_{y}_pre_p", round(float(w["pvalue"]), 3)); put(f"match_{y}_event", {e: [round(float(f.coef()[n]), 1), round(float(f.se()[n]), 1)] for e, n in names})


if __name__ == "__main__":
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    for c in sys.argv[1:]:
        print("==", c, flush=True); R.clear()
        globals()[c]()
        old[c] = dict(R)
        OUT.write_text(json.dumps(old, indent=1, default=str) + "\n")
