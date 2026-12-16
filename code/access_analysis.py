#!/usr/bin/env python3
"""
Who arbitrages between Ethereum DEX pools of Ondo tokens and the issuer, and how much is left on the table.

1. Atomic arbitrage: swaps in the same transaction as an issuer mint or redemption; the identities behind
   them, their concentration and the gas they pay.
2. Deviations from the issuer's band (code/dex_analysis.py) and the depth available to trade them back,
   from the pool's in-range liquidity after each swap (Uniswap v3 and v4), so each deviation has a dollar
   value: the gross profit a trader with issuer access could take before gas.
3. Persistence: episodes of consecutive out-of-band prices in a pool, their length and how they end.
4. Cross-section: per-token deviation against arbitrage activity.

Output: results/acc_numbers.tex, results/tab_access.tex, results/fig_access_a.pdf, results/fig_access_b.pdf
"""
import json

import numpy as np
import pandas as pd

import dex_analysis as X
import dex_evm as E
import stocks_analysis as S

M = {}


def macro(k, v):
    M[k] = v


def f(x, nd=1):
    return "--" if x is None or not np.isfinite(x) else f"{x:,.{nd}f}"


def depth_to_band(J):
    """USD of quote token needed to move the pool price from its post-swap level to the nearer edge of the
    issuer's band plus the pool fee, using the in-range liquidity reported by the swap event. The gross
    profit of taking the deviation is about half the excess at the mid times that depth."""
    hi = J.mint * np.exp(J.fee_bp / 1e4)                  # in logs, as the excess `net` is measured
    lo = J.redeem * np.exp(-J.fee_bp / 1e4)
    edge = np.where(J.mid > hi, hi, np.where(J.mid < lo, lo, np.nan))
    r = edge * 10.0 ** (J.qdec - 18)                      # quote per token in raw units
    is0 = J.token_is_0.astype(bool).values
    pr = np.where(is0, r, 1 / r)
    sq = np.sqrt(pr)
    dq = np.where(is0, np.abs(sq - J.sqrtp), np.abs(1 / sq - 1 / J.sqrtp)) * J.liq
    depth = dq / 10.0 ** J.qdec
    depth = np.where(J.kind.isin(["uni_v3", "uni_v4"]) & (J.liq > 0), depth, np.nan)
    return pd.Series(depth, index=J.index), pd.Series(depth * (J.net / 1e4) / 2, index=J.index)


def gas_usd(txs, times):
    """Gas paid by each transaction, in USD at the hourly ETH price; receipts from the fetched set."""
    p = S.DATA / "dex_evm" / "mev_receipts.jsonl"
    if not p.exists():
        return pd.Series(dtype=float)
    rec = {}
    for l in open(p):
        x = json.loads(l)
        rec[x["transactionHash"].lower()] = int(x["gasUsed"], 16) * int(x["effectiveGasPrice"], 16) / 1e18
    eth = E.hourly("ETH-USD")
    # one row per transaction (a transaction can hold several swaps), times in UTC
    tm = pd.Series(pd.DatetimeIndex(times).tz_convert("UTC") if pd.DatetimeIndex(times).tz is not None
                   else pd.DatetimeIndex(times).tz_localize("UTC"), index=txs.str.lower().values)
    tm = tm[~tm.index.duplicated()]
    g = pd.Series({t: rec.get(t, np.nan) for t in tm.index}, dtype=float).dropna()
    i = eth.index.searchsorted(pd.DatetimeIndex(tm.loc[g.index]), side="right") - 1
    return g * eth.values[np.clip(i, 0, None)]


def episodes(J):
    """Runs of consecutive out-of-band prices in a pool. An episode ends with the first in-band swap in the
    same pool; it is censored if the next swap is more than a day later or there is none."""
    J = J.sort_values(["pool", "time"]).copy()
    J["out"] = J.net > 0
    J["start"] = J.out & ~J.groupby("pool").out.shift(1, fill_value=False)
    J["ep"] = J.groupby("pool").start.cumsum()
    rows = []
    for (pool, ep), x in J[J.out].groupby(["pool", "ep"]):
        nxt = J[(J.pool == pool) & (J.time > x.time.max())].head(1)
        gap = (nxt.time.iloc[0] - x.time.max()) if len(nxt) else pd.NaT
        closed = len(nxt) > 0 and gap <= pd.Timedelta("1D")
        rows.append(dict(pool=pool, ticker=x.ticker.iloc[0], n=len(x), start=x.time.min(), end=x.time.max(),
                         minutes=(x.time.max() - x.time.min()).total_seconds() / 60 + (gap.total_seconds() / 60 if closed else 0),
                         profit_max=x.profit.max(), excess_med=x.net.median(), dark=bool(x.dark.iloc[0]),
                         post=bool(x.post.iloc[0]), closed=closed, closed_by_arb=bool(nxt.atomic.iloc[0]) if closed else False,
                         close_block=int(nxt.block.iloc[0]) if closed and "block" in nxt else -1))
    return pd.DataFrame(rows)


def main():
    df = S.primary()
    eth = df[df.chain == "eth"]
    T = X.load()
    T = T[(T.chain == "eth") & T.quote_symbol.isin(["USDC", "USDT", "USDon"])].copy()
    ptx = set(eth.tx.str.lower())
    T["atomic"] = T.tx.str.lower().isin(ptx)

    # 1. atomic arbitrage and the identities behind it
    macro("accSwaps", f"{len(T):,}")
    macro("accSwapUSD", f(T.usd.sum() / 1e6, 0))
    macro("accAtomicN", f(100 * T.atomic.mean()))
    macro("accAtomicUSD", f(100 * T[T.atomic].usd.sum() / T.usd.sum(), 0))
    arb = eth[eth.tx.str.lower().isin(set(T[T.atomic].tx.str.lower()))]
    byu = arb.groupby("user_id").usd.sum().sort_values(ascending=False)
    macro("accArbUsers", f"{len(byu)}")
    macro("accArbTopFive", f(100 * byu.head(5).sum() / byu.sum(), 0))
    macro("accArbTopOne", f(100 * byu.iloc[0] / byu.sum(), 0))
    macro("accIssuerUsers", f"{eth.user_id.nunique()}")
    macro("accIssuerUsersPost", f"{eth[eth.time > S.ENGINE_START].user_id.nunique()}")
    macro("accArbUsersDark", f"{arb[S.dark(arb.time)].user_id.nunique()}")
    macro("accAtomicDarkN", f"{int(T[T.atomic & T.dark].shape[0]):,}")
    g = gas_usd(T[T.atomic].tx, T[T.atomic].time)
    macro("accGasN", f"{len(g):,}")
    macro("accGasMed", f(g.median(), 2))
    macro("accGasNinety", f(g.quantile(0.9), 2))
    gas_med = g.median() if len(g) else 5.0

    # 2. the band and the depth behind each deviation
    J = X.band(df, T)
    J = J[J.chain == "eth"].reset_index(drop=True)
    J["depth"], J["profit"] = depth_to_band(J)
    J["out"] = J.net > 0
    macro("accBandN", f"{len(J):,}")
    macro("accBandDepthCov", f(100 * J[J.out].depth.notna().mean(), 0))
    # in-range liquidity overstates depth when the move crosses ticks: flag depths above the pool's whole volume
    vol = J.groupby("pool").usd.transform("sum")
    big = J.out & (J.depth > vol)
    macro("accDepthOverVolN", f"{int(big.sum()):,}")
    macro("accDepthOverVolProfitShare", f(100 * J[big].profit.sum() / J[J.out].profit.sum(), 1))
    macro("accOpenProfitSum", f(J[J.out & ~J.dark].profit.sum() / 1e3, 0))
    for lab, w in (("Open", ~J.dark), ("Dark", J.dark), ("OpenPost", ~J.dark & J.post), ("OpenPre", ~J.dark & ~J.post)):
        z = J[w]
        o = z[z.out]
        macro(f"acc{lab}N", f"{len(z):,}")
        macro(f"acc{lab}Out", f(100 * z.out.mean(), 0))
        macro(f"acc{lab}Excess", f(o.net.median(), 0))
        macro(f"acc{lab}ExcessW", f(np.average(o.net, weights=o.usd) if len(o) else np.nan, 0))
        macro(f"acc{lab}SwapMed", f(o.usd.median(), 0))
        macro(f"acc{lab}DepthMed", f(o.depth.median(), 0))
        macro(f"acc{lab}ProfitMed", f(o.profit.median(), 2))
        macro(f"acc{lab}ProfitNinety", f(o.profit.quantile(0.9), 0))
        macro(f"acc{lab}AboveGas", f(100 * (o.profit > gas_med).mean(), 0))
        macro(f"acc{lab}AboveHundred", f(100 * (o.profit > 100).mean(), 0))
        macro(f"acc{lab}AtomicShare", f(100 * o.atomic.mean(), 0))
        macro(f"acc{lab}AtomicShareIn", f(100 * z[~z.out].atomic.mean(), 0))
    # the deviation an atomic arbitrage leaves behind: the pool price after the arbitrageur's own swap
    a = J[J.atomic]
    macro("accAfterArbOut", f(100 * a.out.mean(), 0))
    macro("accAfterArbExcess", f(a.net.median(), 0))
    macro("accAfterArbProfitMed", f(a[a.out].profit.median(), 2))

    # 3. episodes
    Ep = episodes(J)
    o = Ep[~Ep.dark]
    macro("accEpN", f"{len(o):,}")
    macro("accEpClosed", f(100 * o.closed.mean(), 0))
    macro("accEpMinutesMed", f(o[o.closed].minutes.median(), 0))
    macro("accEpMinutesSeventyFive", f(o[o.closed].minutes.quantile(0.75), 0))
    macro("accEpByArb", f(100 * o[o.closed].closed_by_arb.mean(), 0))
    macro("accEpProfitMedMax", f(o.profit_max.median(), 2))
    macro("accEpProfitSum", f(o.profit_max.sum() / 1e3, 0))
    macro("accEpProfitSumAboveGas", f(o[o.profit_max > gas_med].profit_max.sum() / 1e3, 0))
    macro("accEpAboveGas", f(100 * (o.profit_max > gas_med).mean(), 0))
    macro("accEpAboveGasN", f"{int((o.profit_max > gas_med).sum()):,}")
    big = o[o.profit_max > gas_med]
    macro("accEpBigClosed", f(100 * big.closed.mean(), 0))
    macro("accEpBigByArb", f(100 * big[big.closed].closed_by_arb.mean(), 0))
    macro("accEpBigMinutesMed", f(big[big.closed].minutes.median(), 0))

    # 3b. the same statistics on the twelve tokens the paper studies, and the fixed-cost test of Proposition 3.3(ii):
    # if gas binds, episodes worth more than gas should close by arbitrage far more often than those worth less
    TWELVE = {"SPY", "QQQ", "NVDA", "TSLA", "AAPL", "GOOGL", "MSFT", "AMZN", "META", "COIN", "MSTR", "CRCL"}
    J12 = J[J.ticker.isin(TWELVE)]
    z = J12[~J12.dark]; o = z[z.out]
    macro("accTwN", f"{len(z):,}"); macro("accTwSwapShare", f(100 * len(J12) / len(J), 0))
    macro("accTwOut", f(100 * z.out.mean(), 0)); macro("accTwExcess", f(o.net.median(), 0))
    macro("accTwDepthMed", f(o.depth.median(), 0)); macro("accTwProfitMed", f(o.profit.median(), 2))
    macro("accTwAboveGas", f(100 * (o.profit > gas_med).mean(), 0))
    macro("accTwDarkOut", f(100 * J12[J12.dark].out.mean(), 0)); macro("accTwDarkN", f"{int(J12.dark.sum()):,}")
    E12 = episodes(J12); e = E12[~E12.dark]
    macro("accTwEpN", f"{len(e):,}")
    bigt = e[e.profit_max > gas_med]
    macro("accTwEpBigByArb", f(100 * bigt[bigt.closed].closed_by_arb.mean(), 0))
    # two-transaction arbitrage cannot be linked by address (swap events carry none), so bound it: an episode is
    # possibly closed by it if an issuer trade in the same token lands on Ethereum within five blocks before the
    # closing swap. Atomic closes are the lower bound, atomic or nearby-issuer closes the upper bound.
    blk = {tk: np.sort(g.block.values) for tk, g in eth.groupby("ticker")}
    def near(r):
        b = blk.get(r.ticker)
        if b is None or r.close_block < 0:
            return False
        i = np.searchsorted(b, r.close_block - 5)
        return i < len(b) and b[i] <= r.close_block
    for E_, tag in ((Ep, ""), (E12, "Tw")):
        E_["near"] = E_.apply(near, axis=1)
        E_["arb_hi"] = E_.closed_by_arb | E_.near
        # dollar bins of the most an episode was worth, disjoint
        for lab, lo_, hi_ in (("BinA", 0, 1), ("BinB", 1, 10), ("BinC", 10, np.inf)):
            x = E_[~E_.dark & E_.closed & (E_.profit_max > lo_) & (E_.profit_max <= hi_)]
            macro(f"acc{tag}Ep{lab}N", f"{len(x):,}")
            macro(f"acc{tag}Ep{lab}Lo", f(100 * x.closed_by_arb.mean(), 0) if len(x) else "--")
            macro(f"acc{tag}Ep{lab}Hi", f(100 * x.arb_hi.mean(), 0) if len(x) else "--")
    # slope of closure on the log of the value at stake, the twelve tokens' open-hour closed episodes, linear
    # probability with token effects, bootstrap over pools; for the atomic lower bound and the near-issuer upper bound
    e = E12[~E12.dark & E12.closed & (E12.profit_max > 0)].copy()
    e["lv"] = np.log10(e.profit_max)
    def slope(z, col):
        y = z[col].astype(float) - z.groupby("ticker")[col].transform("mean")
        x = z.lv - z.groupby("ticker").lv.transform("mean")
        return (x * y).sum() / (x ** 2).sum() if (x ** 2).sum() > 0 else np.nan
    rngb = np.random.default_rng(2)
    pools = e.pool.unique()
    gp = {pp: e[e.pool == pp] for pp in pools}
    for col, lab in (("closed_by_arb", "Atomic"), ("arb_hi", "Upper")):
        b = slope(e, col)
        bs = [slope(pd.concat([gp[q] for q in rngb.choice(pools, len(pools))]), col) for _ in range(1000)]
        macro(f"accTwSlope{lab}", f(100 * b, 1)); macro(f"accTwSlope{lab}Lo", f(100 * np.nanpercentile(bs, 2.5), 1)); macro(f"accTwSlope{lab}Hi", f(100 * np.nanpercentile(bs, 97.5), 1))
    macro("accTwSlopeN", f"{len(e):,}"); macro("accTwSlopePools", f"{len(pools)}")
    for lab, w in (("Above", Ep.profit_max > 2 * gas_med), ("Below", Ep.profit_max <= gas_med)):
        x = Ep[~Ep.dark & w & Ep.closed]
        macro(f"accEpByArb{lab}Gas", f(100 * x.closed_by_arb.mean(), 0)); macro(f"accEpByArb{lab}GasN", f"{len(x):,}")
    x = Ep[~Ep.dark & (Ep.profit_max > 10 * gas_med) & Ep.closed]
    macro("accEpByArbTenGas", f(100 * x.closed_by_arb.mean(), 0)); macro("accEpByArbTenGasN", f"{len(x):,}")

    # 4. cross-section by token, open hours
    z = J[~J.dark]
    arb_tk = arb.assign(ticker=arb.ticker).groupby("ticker").user_id.nunique()
    rows = []
    for tk, x in z.groupby("ticker"):
        if len(x) < 100:
            continue
        o = x[x.out]
        rows.append(dict(ticker=tk, n=len(x), usd=x.usd.sum() / 1e6, out=100 * x.out.mean(), excess=o.net.median(),
                         depth=o.depth.median(), profit=o.profit.median(), atomic=100 * x.atomic.mean(),
                         arbs=int(arb_tk.get(tk, 0))))
    C = pd.DataFrame(rows).sort_values("usd", ascending=False)
    rho = C[["out", "arbs"]].corr(method="spearman").iloc[0, 1]
    rho2 = C[["out", "atomic"]].corr(method="spearman").iloc[0, 1]
    macro("accCsTokens", f"{len(C)}")
    macro("accCsRhoArbs", f(rho, 2))
    macro("accCsRhoAtomic", f(rho2, 2))
    macro("accCsNoArbTokens", f"{int((C.arbs == 0).sum())}")
    macro("accCsNoArbOut", f(C[C.arbs == 0].out.mean(), 0))
    macro("accCsArbOut", f(C[C.arbs > 0].out.mean(), 0))
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Ethereum pools by token, open hours. Volume in \$ million, excess in bp, depth and profit in \$.}",
             r"\label{tab:access}", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r"Token & Swaps & \$m & Outside & Excess & Depth & Profit & Atomic & Arbs \\", r"\midrule"]
    for _, r in C.head(12).iterrows():
        lines.append(f"{r.ticker} & {r.n:,} & {f(r.usd, 2)} & {f(r.out, 0)}\\% & {f(r.excess, 0)} & {f(r.depth, 0)} & {f(r.profit, 1)} & {f(r.atomic, 0)}\\% & {r.arbs} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (S.RES / "tab_access.tex").write_text("\n".join(lines) + "\n")

    # figures: (a) available profit per out-of-band price, (b) deviations and arbitrage by month
    import matplotlib.pyplot as plt
    import palette as Pl
    Pl.setup()
    fig, ax = plt.subplots(figsize=(Pl.COL_W, 1.5))
    for lab, w, col in (("open hours", ~J.dark, Pl.NAVY), ("dark window", J.dark, Pl.AMBER)):
        p = J[w & J.out].profit.dropna()
        p = np.sort(p[p > 0])
        ax.plot(p, np.arange(1, len(p) + 1) / len(p), color=col, label=lab)
    ax.axvline(gas_med, color=Pl.GREY, lw=0.7, ls="--")
    ax.text(gas_med * 1.15, 0.05, "median gas", fontsize=6, color=Pl.GREY)
    ax.set_xscale("log")
    ax.set_xlabel("gross profit available ($)")
    ax.set_ylabel("share of prices")
    ax.legend(loc="upper left")
    fig.savefig(S.RES / "fig_access_a.pdf")
    plt.close(fig)
    m = J[~J.dark].assign(month=J.time.dt.tz_convert(None).dt.to_period("M")).groupby("month").agg(out=("out", "mean"), atomic=("atomic", "mean"), n=("out", "size"))
    m = m[m.n >= 100]
    u = arb.assign(month=arb.time.dt.tz_convert(None).dt.to_period("M")).groupby("month").user_id.nunique().reindex(m.index).fillna(0)
    fig, ax = plt.subplots(figsize=(Pl.COL_W, 1.5))
    x = m.index.to_timestamp()
    ax.plot(x, 100 * m.out, color=Pl.RED, marker="o", ms=2, lw=0.9, label="prices outside band (%)")
    ax.plot(x, 100 * m.atomic, color=Pl.NAVY, marker="s", ms=2, lw=0.9, label="atomic arbitrage (% of swaps)")
    ax.set_ylabel("%")
    ax2 = ax.twinx()
    ax2.bar(x, u.values, width=20, color=Pl.GREY, alpha=0.35, label="arbitrageurs active")
    ax2.set_ylabel("identities")
    ax2.spines["top"].set_visible(False)
    ax.axvline(S.ENGINE_START.tz_localize(None), color=Pl.INK, lw=0.6, ls="--")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=5.5)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    fig.savefig(S.RES / "fig_access_b.pdf")
    plt.close(fig)

    (S.RES / "acc_numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")
    print(C.head(12).round(1).to_string(index=False))
    for k, v in sorted(M.items()):
        print(k, v)


if __name__ == "__main__":
    main()
