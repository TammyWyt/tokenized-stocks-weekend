#!/usr/bin/env python3
"""
Every DEX swap in Ondo tokens on Ethereum (code/dex_evm.py) against the issuer's quotes.

1. Band (Prop. 1): the pool's price after each swap (fee- and impact-free) against the issuer's nearest mint
   and redemption of the same token on the same chain within ten minutes; distance outside
   [redemption, mint] in bp, and that distance net of the pool's fee tier, which is the arbitrage bound for
   a trader who can mint or redeem at the issuer; dark window vs open hours.
2. Dark-window noise: dispersion of DEX prices in the dark window unrelated to the weekend gap, before and
   after weekend issuance, against Kraken on the same tokens and weekends (difference-in-differences).
3. Activity: dark-window share of DEX swaps by week and chain.

Output: results/dex_numbers.tex, results/tab_dex.tex
"""
import numpy as np
import pandas as pd

import stocks_analysis as S

D = S.DATA / "dex_evm"
M = {}


def macro(k, v):
    M[k] = v


def f(x, nd=1):
    return "--" if x is None or not np.isfinite(x) else f"{x:,.{nd}f}"


def load():
    T = pd.read_csv(D / "dex_trades.csv.gz", parse_dates=["time"])
    T = T[(T.time < S.SAMPLE_END) & T.ticker.notna() & (T.usd >= 1)]
    out = []
    for tk, x in T.groupby("ticker"):
        try:
            h = S.stock_hourly(tk)["close"]
        except Exception:  # noqa: BLE001
            continue
        x = x.sort_values("time")
        ref = h.reindex(x.time, method="ffill").values
        x["ratio"] = x.price / ref
        x["mratio"] = x.mid / ref
        out.append(x)
    T = pd.concat(out)
    T = T[(T.ratio > 0.8) & (T.ratio < 1.25) & (T.mratio > 0.8) & (T.mratio < 1.25)].copy()
    T["dark"] = S.dark(T.time)
    T["post"] = T.time > S.ENGINE_START
    return T


def band(df, T, tol="10min", pair="1min"):
    """The issuer's band at each swap: the nearest mint-redemption pair of the same token on the same chain
    whose two trades are within `pair` of each other (so the band is concurrent and not inverted), taken
    within `tol` of the swap."""
    out = []
    for (ch, tk), x in T.groupby(["chain", "ticker"]):
        q = df[(df.ticker == tk) & (df.chain == ch)]
        m = q[q.side == 0][["time", "price"]].rename(columns={"price": "mint"}).sort_values("time")
        r = q[q.side == 1][["time", "price"]].rename(columns={"price": "redeem", "time": "tr"}).sort_values("tr")
        if m.empty or r.empty:
            continue
        b = pd.merge_asof(m, r, left_on="time", right_on="tr", direction="nearest", tolerance=pd.Timedelta(pair)).dropna()
        b = b[b.mint >= b.redeem].rename(columns={"time": "tb"})[["tb", "mint", "redeem"]]
        if b.empty:
            continue
        j = pd.merge_asof(x.sort_values("time"), b, left_on="time", right_on="tb", direction="nearest",
                          tolerance=pd.Timedelta(tol))
        out.append(j.dropna(subset=["mint", "redeem"]))
    J = pd.concat(out)
    J["outside"] = (np.log(J.mid / J.mint).clip(lower=0) + np.log(J.redeem / J.mid).clip(lower=0)) * 1e4
    J["net"] = (J.outside - J.fee_bp).clip(lower=0)
    J["inside"] = J.outside == 0
    J["hs"] = np.log(J.mint / J.redeem) / 2 * 1e4
    J["tomid"] = np.abs(np.log(J.mid / np.sqrt(J.mint * J.redeem))) * 1e4   # independent of the band's width
    return J


def main():
    df = S.primary()
    T = load()
    macro("dexN", f"{len(T):,}")
    macro("dexUSD", f"{T.usd.sum() / 1e6:,.0f}")
    macro("dexTickers", f"{T.ticker.nunique()}")
    macro("dexPools", f"{T.pool.nunique()}")
    for ch, tag in (("eth", "Eth"),):
        z = T[T.chain == ch]
        macro(f"dexN{tag}", f"{len(z):,}")
        macro(f"dexUSD{tag}", f"{z.usd.sum() / 1e6:,.0f}")
        macro(f"dexPools{tag}", f"{z.pool.nunique()}")
    # dark-window share of swaps, before and after weekend issuance (weeks from February 2026)
    a = T[T.time >= S.ACT_START]
    macro("dexDarkSharePre", f(100 * a[~a.post].dark.mean()))
    macro("dexDarkSharePost", f(100 * a[a.post].dark.mean()))
    macro("dexDarkUSDSharePre", f(100 * a[~a.post & a.dark].usd.sum() / a[~a.post].usd.sum()))
    macro("dexDarkUSDSharePost", f(100 * a[a.post & a.dark].usd.sum() / a[a.post].usd.sum()))

    J = band(df, T[T.quote_symbol.isin(["USDC", "USDT", "USDon"])])   # stablecoin pools: no ETH conversion
    rows = []
    for ch, chn in (("eth", "Ethereum"),):
        z = J[J.chain == ch]
        for lab, w in (("Open, before", (~z.post) & (~z.dark)), ("Open, after", z.post & (~z.dark)),
                       ("Dark, after", z.post & z.dark)):
            y = z[w]
            rows.append((chn, lab, len(y), y.outside.median(), 100 * y.inside.mean(), 100 * (y.net == 0).mean(),
                         y.net.mean(), y.tomid.median(), y.hs.median()))
    B = pd.DataFrame(rows, columns=["chain", "cell", "n", "med", "inside", "nofee", "netmean", "tomid", "hs"])
    for _, r in B.iterrows():
        tag = {"Open, before": "OpenPre", "Open, after": "OpenPost", "Dark, after": "DarkPost"}[r.cell]
        macro(f"dexBand{tag}N", f"{r.n:,}")
        macro(f"dexBand{tag}Med", f(r.med))
        macro(f"dexBand{tag}In", f(r.inside, 0))
        macro(f"dexBand{tag}Fee", f(r.nofee, 0))
        macro(f"dexBand{tag}Net", f(r.netmean))
        macro(f"dexBand{tag}Mid", f(r.tomid))
        macro(f"dexBand{tag}HS", f(r.hs))
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Ondo pools on Ethereum against the issuer's band. To mid and Outside: median distance to the mid and beyond the band, bp; Inside and Within fee: shares of prices; Excess: mean distance beyond the band, bp.}",
             r"\label{tab:dex}", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Hours & $n$ & To mid & Outside & Inside & Within fee & Excess \\", r"\midrule"]
    for _, r in B.iterrows():
        lines.append(f"{r.cell} & {r.n:,} & {f(r.tomid)} & {f(r.med)} & {f(r.inside, 0)}\\% & {f(r.nofee, 0)}\\% & {f(r.netmean)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (S.RES / "tab_dex.tex").write_text("\n".join(lines) + "\n")

    # dark-window noise relative to Kraken on the same tokens and weekends
    Sx = S.half_spreads(df, "1min")
    dm = S.add_mid(df, Sx)
    krs = S.kraken()
    sec = T[T.ticker.isin(krs)][["ticker", "time", "mid", "usd"]].rename(columns={"mid": "price"})
    out, (did, lo, hi), nw = S.noise_did(sec, dm, krs)
    macro("dexNoisePre", f(out[("ondo", False)][0], 0))
    macro("dexNoisePost", f(out[("ondo", True)][0], 0))
    macro("dexNoiseKrPre", f(out[("kraken", False)][0], 0))
    macro("dexNoiseKrPost", f(out[("kraken", True)][0], 0))
    macro("dexNoiseDiD", f(did, 0))
    macro("dexNoiseDiDLo", f(lo, 0))
    macro("dexNoiseDiDHi", f(hi, 0))
    macro("dexNoiseNW", f"{nw}")
    macro("dexNoiseN", f"{out[('ondo', False)][1] + out[('ondo', True)][1]:,}")
    (S.RES / "dex_numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")
    print(B)
    print(M)


if __name__ == "__main__":
    main()
