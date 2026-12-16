#!/usr/bin/env python3
"""
Weekend capture and the issuer anchor on venues beyond Kraken (hourly candles from code/fetch_venues.py).

1. Capture curves for single stocks on post-switch weekends, by venue, with the issuer's quote matched to
   each venue's token-weekends (issuer minus venue, 90% bootstrap interval over weekends).
2. Ondo's own tokens on centralized exchanges (Gate, MEXC): distance of the hourly close from the issuer's
   mid in the same hour, by session, before and after weekend quoting began.

Outputs: results/venue_numbers.tex (macros), results/tab_venues.tex, results/fig_venues.pdf,
results/venue_capture.csv.
"""
import numpy as np
import pandas as pd

import stocks_analysis as S

RES, DATA = S.RES, S.DATA
VENUES = {"kraken": "Kraken, xStocks", "bybit_x": "Bybit, xStocks", "gate_x": "Gate, xStocks",
          "mexc_x": "MEXC, xStocks", "gate_on": "Gate, Ondo", "mexc_on": "MEXC, Ondo",
          "hl_perp": "Hyperliquid perps",
          "dex_sol_x": "Solana DEXs, xStocks", "dexevm_eth": "Ethereum DEXs, Ondo",
          "dex_other": "Other DEXs"}
MIN_TW = 60   # token-weekends a venue needs to enter the capture table
# GeckoTerminal hourly bars for Solana and other chains; Ondo tokens on Ethereum come from every swap log
# instead (code/dex_evm.py)
DEX_GROUPS = {"dex_sol_x": lambda r: r.network == "solana" and r.family == "xStocks",
              "dex_other": lambda r: not ((r.network == "solana" and r.family == "xStocks") or
                                          (r.network == "eth" and r.family == "Ondo"))}
LABS = ["Sun 12", "Sun 17", "Sun 20", "Mon 03", "Mon 09"]
M = {}
FIRST = {}
NPOOLS = {}
NETS = set()
NET_NAMES = {"solana": "Solana", "eth": "Ethereum", "bsc": "BNB Chain", "robinhood": "Robinhood Chain", "base": "Base",
             "arbitrum": "Arbitrum", "avax": "Avalanche", "near": "NEAR", "ton": "TON", "cardano": "Cardano",
             "kava": "Kava", "cro": "Cronos", "arc": "Arc", "hyperevm": "HyperEVM", "hyperliquid": "Hyperliquid"}


def macro(k, v):
    M[k] = v


def load(venue):
    """{ticker: DataFrame(price, w)} from bars with trades; a market is kept if its median close is within a
    factor of 1.5 of the underlying's median daily close over the same days (drops symbol collisions)."""
    out, dropped = {}, []
    for f in sorted((DATA / "venues" / venue).glob("*.csv")):
        t = f.stem
        x = pd.read_csv(f)
        x = x[(x.qv > 0) & (x.close > 0)]
        if len(x) < 48:
            continue
        x["time"] = pd.to_datetime(x.t, unit="s", utc=True)
        x = x.set_index("time").sort_index()
        try:
            d = S.stock_daily(t)
        except Exception:  # noqa: BLE001
            continue
        day = x.close.groupby(x.index.tz_convert(S.NY).tz_localize(None).normalize()).median()
        j = pd.concat([day.rename("v"), d["close"].rename("y")], axis=1).dropna()
        if len(j) < 5 or not (1 / 1.5 < (j.v / j.y).median() < 1.5):
            dropped.append(t)
            continue
        out[t] = pd.DataFrame({"price": x.close, "w": x.qv})
        FIRST[venue] = min(FIRST.get(venue, x.index[0]), x.index[0])
    return out, dropped


def price_ok(x, t):
    """Median daily close within a factor of 1.5 of the underlying's close."""
    try:
        d = S.stock_daily(t)
    except Exception:  # noqa: BLE001
        return False
    day = x.close.groupby(x.index.tz_convert(S.NY).tz_localize(None).normalize()).median()
    j = pd.concat([day.rename("v"), d["close"].rename("y")], axis=1).dropna()
    return len(j) >= 5 and 1 / 1.5 < (j.v / j.y).median() < 1.5


def load_dex(group):
    """Pools of one group (code/fetch_dex.py), pooled by ticker: bars with trades from every pool that passes
    the price check."""
    f = DATA / "dex" / "pools.csv"
    if not f.exists():
        return {}, []
    P = pd.read_csv(f)
    P = P[P.apply(DEX_GROUPS[group], axis=1)]
    parts, dropped = {}, []
    for _, r in P.iterrows():
        g = DATA / "dex" / r.network / f"{r.pool}.csv"
        if not g.exists():
            continue
        x = pd.read_csv(g)
        x = x[(x.qv > 0) & (x.close > 0)]
        if len(x) < 48:
            continue
        x["time"] = pd.to_datetime(x.t, unit="s", utc=True)
        x = x.set_index("time").sort_index()
        if not price_ok(x, r.ticker):
            dropped.append(f"{r.network}:{r.symbol}")
            continue
        parts.setdefault(r.ticker, []).append(x)
        FIRST[group] = min(FIRST.get(group, x.index[0]), x.index[0])
        NPOOLS[group] = NPOOLS.get(group, 0) + 1
        NETS.add(r.network)
    out = {t: pd.concat(v).sort_index().rename(columns={"close": "price", "qv": "w"})[["price", "w"]]
           for t, v in parts.items()}
    return out, dropped


def load_dexevm(chain):
    """Every swap of Ondo tokens on one chain's DEXs, as trades (price, USD value)."""
    if not (DATA / "dex_evm" / "dex_trades.csv.gz").exists():
        return {}, []
    import dex_analysis
    T = dex_analysis.load()            # the same price-checked swaps as the band test
    T = T[T.chain == chain]
    out, dropped = {}, []
    for t, x in T.groupby("ticker"):
        x = x.set_index("time").sort_index()
        bars = x.price.rename("close").to_frame()
        if len(x) < 48 or not price_ok(bars, t):
            dropped.append(t)
            continue
        out[t] = pd.DataFrame({"price": x.mid, "w": x.usd})   # pool price after the swap
        FIRST[f"dexevm_{chain}"] = min(FIRST.get(f"dexevm_{chain}", x.index[0]), x.index[0])
    NPOOLS[f"dexevm_{chain}"] = int(T[T.ticker.isin(out)].pool.nunique())
    return out, dropped


def matched_diff(Q, V, lab, n_boot=1000):
    return S.tost(Q, V, lab, n_boot=n_boot)


def matched_caps(Q, V, lab):
    """Capture of the issuer and of the venue on the single-stock token-weekends both price at lab."""
    J = Q[Q.kind == "stock"].merge(V, on=["ticker", "close_day"], suffixes=("_q", "_k")).rename(columns={"g_q": "g"})
    z = J.dropna(subset=[f"{lab}_q", f"{lab}_k"])
    if len(z) < 10:
        return np.nan, np.nan, len(z)
    c = {s_: np.cov(z[f"{lab}_{s_}"], z.g)[0, 1] / np.var(z.g, ddof=1) for s_ in ("q", "k")}
    return c["q"], c["k"], len(z)


def anchor(df_mid, on, Sx):
    """Ondo tokens on CEXs: ln(close / issuer mid) in bp, issuer mid = median over the bar's hour."""
    rows = []
    for t, x in on.items():
        q = df_mid[df_mid.ticker == t]
        if q.empty:
            continue
        qm = q.set_index("time")["mid"].sort_index()
        qh = qm.groupby(qm.index.ceil("1h")).median()   # bar end, as for the candles
        j = pd.concat([x.price.rename("p"), qh.rename("m")], axis=1).dropna()
        if j.empty:
            continue
        j["dev"] = 1e4 * np.log(j.p / j.m)
        j["ticker"] = t
        rows.append(j)
    A = pd.concat(rows)
    A["time"] = A.index
    A["session"] = S.session_of(A["time"] - pd.Timedelta("30min"))   # bar midpoint
    A["post"] = A["time"] > S.ENGINE_START
    return A


def anchor_did(treat, control, n_boot=2000, same_tokens=True, placebo=None):
    """Prop. 1 on one exchange: dark-window noise (residual s.d. of the last price in each non-overlapping
    four-hour dark window, after regressing on the weekend gap) of Ondo tokens, which the issuer quotes on
    weekends after the switch, against xStocks, which no issuer quotes on weekends, before and after;
    same weekends on both sides; bootstrap over weekends."""
    if same_tokens:
        tk = set(treat) & set(control)
        treat, control = {t: treat[t] for t in tk}, {t: control[t] for t in tk}
    T = S.hourly_panel(treat, "4h", 1, how="last")
    C = S.hourly_panel(control, "4h", 1, how="last")
    if placebo is not None:   # pre-switch weekends only, with a fake switch date
        T, C = T[~T.post].copy(), C[~C.post].copy()
        T["post"] = pd.to_datetime(T.close_day) >= placebo
        C["post"] = pd.to_datetime(C.close_day) >= placebo
    days = set(T.close_day) & set(C.close_day)
    L = pd.concat([P[P.close_day.isin(days)].melt(id_vars=["ticker", "close_day", "g", "post"], value_vars=S.DARK_COLS)
                   .dropna().assign(venue=v) for P, v in ((T, "ondo"), (C, "x"))])

    def sd(z):
        if len(z) < 10:
            return np.nan
        b = np.cov(z.value, z.g)[0, 1] / np.var(z.g, ddof=1)
        return float(np.std(z.value - b * z.g, ddof=1)) * 1e4

    def stat(z):
        return (sd(z[(z.venue == "ondo") & z.post]) - sd(z[(z.venue == "ondo") & ~z.post])) - \
               (sd(z[(z.venue == "x") & z.post]) - sd(z[(z.venue == "x") & ~z.post]))

    cells = {(v, p): (sd(L[(L.venue == v) & (L.post == p)]), int(((L.venue == v) & (L.post == p)).sum()))
             for v in ("ondo", "x") for p in (False, True)}
    lo, hi = S.boot_ci({d: g for d, g in L.groupby("close_day")}, stat, n_boot)
    wk = L.groupby("post").close_day.nunique()
    return cells, stat(L), lo, hi, L.ticker.nunique(), int(wk.get(False, 0)), int(wk.get(True, 0))


def fig(curves, path):
    import matplotlib.pyplot as plt
    import palette as Pl
    Pl.setup()
    cols = [f"{d} {h:02d}" for d, h in S.GRID]
    x = S.hour_axis()
    fig, ax = plt.subplots(figsize=(Pl.COL_W, 2.6))
    sty = {"Ondo issuer quote": dict(color=Pl.NAVY, lw=1.6, zorder=5)}
    # DEX pools that trade too rarely on weekends for the hourly comparison (omitted from Table 2) are not plotted
    thin = {"Ethereum DEXs, Ondo", "Other DEXs"}
    others = [c for c in curves if c not in sty and c not in thin]
    pal = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, name in enumerate(["Ondo issuer quote"] + others):
        c = curves[name]
        ok = c["n"] >= 10
        kw = sty.get(name, dict(color=pal[i % 10], lw=0.9))
        ax.plot(np.array(x)[ok], c["k"][ok], label=name, **kw)
    ax.axhline(0, color="0.6", lw=0.5)
    ax.axhline(1, color="0.6", lw=0.5, ls="--")
    ax.set_ylabel("capture $\\kappa$")
    ticks = [cols.index(c) for c in ("Fri 20", "Sat 12", "Sun 20", "Mon 09")]
    ax.set_xticks([x[i] for i in ticks])
    ax.set_xticklabels(["Fri 20", "Sat 12", "Sun 20", "Mon 9"], fontsize=6)
    ax.legend(fontsize=5.5, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.subplots_adjust(bottom=0.36)
    fig.savefig(path)
    plt.close(fig)


def main():
    df = S.primary()
    Sx = S.half_spreads(df, "1min")
    dm = S.add_mid(df, Sx)
    post = dm[dm.time > S.ENGINE_START]
    cols = [f"{d} {h:02d}" for d, h in S.GRID]

    series = {"kraken": {tk: x[["price"]] for tk, x in S.kraken().items()}}
    drops = {}
    for v in VENUES:
        if v.startswith("dexevm_"):
            series[v], drops[v] = load_dexevm(v.split("_")[1])
        elif v.startswith("dex_"):
            series[v], drops[v] = load_dex(v)
        elif v != "kraken":
            series[v], drops[v] = load(v)
    print({v: (len(s), drops.get(v)) for v, s in series.items()}, flush=True)

    Qser = S.series_from(post, "mid")
    Q = S.hourly_panel(Qser, "2h")
    curves, rows = {}, []
    stk = Q[Q.kind == "stock"]
    curves["Ondo issuer quote"] = S.curves_for(stk, cols)
    for v, name in VENUES.items():
        P = S.hourly_panel(series[v], "2h", 3 if v == "kraken" else 1)
        if P.empty:
            continue
        P = P[P.post]
        z = P[P.kind == "stock"]
        if len(z) < 20:
            continue
        curves[name] = S.curves_for(z, cols)
        r = {"venue": name, "markets": len(series[v]), "tickers_stock": z.ticker.nunique(), "tw": len(z),
             "weekends": z.close_day.nunique()}
        for lab in LABS:
            c = S.capture(z, lab, n_boot=1000)
            t = matched_diff(Q, P, lab)
            kq, kv, mn = matched_caps(Q, P, lab)
            r.update({f"{lab} q": kq, f"{lab} v": kv, f"{lab} mn": mn})
            r.update({f"{lab} k": c["k"], f"{lab} lo": c["lo"], f"{lab} hi": c["hi"], f"{lab} n": c["n"],
                      f"{lab} d": t["k"], f"{lab} dlo": t["lo90"], f"{lab} dhi": t["hi90"], f"{lab} dn": t["n"]})
        rows.append(r)
        print(name, {k: round(v_, 3) if isinstance(v_, float) else v_ for k, v_ in r.items()}, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(RES / "venue_capture.csv", index=False)
    fig(curves, RES / "fig_venues.pdf")

    # issuer anchor: Ondo tokens on Gate and MEXC
    on = {}
    for v in ("gate_on", "mexc_on"):
        for t, x in series.get(v, {}).items():
            on[(v, t)] = x
    A = pd.concat([anchor(dm, {t: x}, Sx).assign(venue=v) for (v, t), x in on.items()
                   if not dm[dm.ticker == t].empty], ignore_index=True)
    A.to_csv(RES / "venue_anchor.csv.gz", index=False)
    g = A.assign(ad=A.dev.abs()).groupby(["post", "session"]).agg(
        med=("ad", "median"), within25=("ad", lambda s: (s <= 25).mean() * 100), n=("ad", "size"),
        tk=("ticker", "nunique"))
    print(g, flush=True)
    for tag, (tr, co, same, pl) in {"Gate": (series["gate_on"], series["gate_x"], True, None),
                                    "All": (series["gate_on"], {**series["bybit_x"], **series["gate_x"]}, False, None),
                                    "Placebo": (series["gate_on"], series["gate_x"], True, pd.Timestamp("2026-03-01"))}.items():
        cells, did, lo, hi, ntk, wpre, wpost = anchor_did(tr, co, same_tokens=same, placebo=pl)
        print("anchor DiD", tag, cells, did, lo, hi, ntk, wpre, wpost, flush=True)
        macro(f"adid{tag}", f"{did:.0f}")
        macro(f"adid{tag}Lo", f"{lo:.0f}")
        macro(f"adid{tag}Hi", f"{hi:.0f}")
        macro(f"adid{tag}Tk", f"{ntk}")
        macro(f"adid{tag}WPre", f"{wpre}")
        macro(f"adid{tag}WPost", f"{wpost}")
        for (v, p), (val, n) in cells.items():
            macro(f"adid{tag}{'On' if v == 'ondo' else 'X'}{'Post' if p else 'Pre'}", f"{val:.0f}")
            macro(f"adid{tag}{'On' if v == 'ondo' else 'X'}{'Post' if p else 'Pre'}N", f"{n:,}")
    write(R, g, A, series)


def f2(x):
    return "--" if x is None or not np.isfinite(x) else f"{x:.2f}"


def write(R, g, A, series):
    Rall, R = R, R[R.tw >= MIN_TW]
    thin = Rall[Rall.tw < MIN_TW]
    cells = [(r[f"{l} dlo"], r[f"{l} dhi"]) for _, r in R.iterrows() for l in ("Sun 20", "Mon 03")]
    macro("vnCells", f"{len(cells)}")
    macro("vnCellsPos", f"{sum(round(lo, 2) > 0 for lo, hi in cells)}")
    macro("vnCellsNeg", f"{sum(round(hi, 2) < 0 for lo, hi in cells)}")
    tw = dict(zip(Rall.venue, Rall.tw))
    macro("vnThinEth", f"{int(tw.get(VENUES['dexevm_eth'], 0))}")
    macro("vnThinOther", f"{int(tw.get(VENUES['dex_other'], 0))}")
    macro("vnMinTW", f"{MIN_TW}")
    macro("vnMarkets", f"{sum(len(series[v]) for v in series if v != 'kraken' and not v.startswith('dex'))}")
    macro("vnPools", f"{sum(v for k, v in NPOOLS.items() if k.startswith('dex_'))}")
    macro("vnPoolsSol", f"{NPOOLS.get('dex_sol_x', 0)}")
    nets = sorted(NET_NAMES.get(n, n) for n in NETS | {"eth"})
    macro("vnChains", ", ".join(nets[:-1]) + " and " + nets[-1])
    macro("vnNChains", f"{len(nets)}")
    macro("vnVenues", f"{len(R)}")
    macro("vnOnMarkets", f"{len(series['gate_on']) + len(series['mexc_on'])}")
    macro("vnOnTickers", f"{A.ticker.nunique()}")
    for (p, s_), r in g.iterrows():
        tag = ("Post" if p else "Pre") + s_.capitalize()
        macro(f"anc{tag}Med", f"{r.med:.0f}")
        macro(f"anc{tag}In", f"{r.within25:.0f}")
        macro(f"anc{tag}N", f"{int(r.n):,}")
    for lab, tag in (("Sun 12", "SunTwelve"), ("Sun 17", "SunSeventeen"), ("Sun 20", "SunTwenty"),
                     ("Mon 03", "MonThree"), ("Mon 09", "MonNine")):
        macro(f"vn{tag}Min", f2(R[f"{lab} v"].min()))     # matched token-weekends
        macro(f"vn{tag}Max", f2(R[f"{lab} v"].max()))
        macro(f"vnIss{tag}Min", f2(R[f"{lab} q"].min()))
        macro(f"vnIss{tag}Max", f2(R[f"{lab} q"].max()))
        macro(f"vnDiff{tag}Min", f2(R[f"{lab} d"].min()))
        macro(f"vnDiff{tag}Max", f2(R[f"{lab} d"].max()))
        macro(f"vnDiff{tag}LoMin", f2(R[f"{lab} dlo"].min()))
        macro(f"vnDiff{tag}HiMax", f2(R[f"{lab} dhi"].max()))
    sd = Rall[Rall.venue == VENUES["dex_sol_x"]]
    if len(sd):
        sd = sd.iloc[0]
        macro("vnSolDexTW", f"{int(sd.tw)}")
        macro("vnSolDexMonThree", f2(sd["Mon 03 k"]))
        macro("vnSolDexMonD", f2(sd["Mon 03 d"]))
        macro("vnSolDexMonDLo", f2(sd["Mon 03 dlo"]))
        macro("vnSolDexMonDHi", f2(sd["Mon 03 dhi"]))
    go = R[R.venue == VENUES["gate_on"]].iloc[0]
    macro("vnGateOnSunD", f2(go["Sun 17 d"]))
    macro("vnGateOnSunDLo", f2(go["Sun 17 dlo"]))
    macro("vnGateOnSunDHi", f2(go["Sun 17 dhi"]))
    macro("vnTW", f"{int(R.tw.sum()):,}")
    hl = R[R.venue == VENUES["hl_perp"]].iloc[0]
    macro("vnPerpMonThree", f2(hl["Mon 03 k"]))
    macro("vnPerpMonThreeD", f2(hl["Mon 03 d"]))
    macro("vnPerpMonThreeDLo", f2(hl["Mon 03 dlo"]))
    macro("vnPerpMonThreeDHi", f2(hl["Mon 03 dhi"]))
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small",
             r"\caption{Venues: markets listed and kept after the price check, single stocks used, post-switch weekends, first bar.}",
             r"\label{tab:venuemkts}", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lrrrrl}", r"\toprule",
             r"Venue & Listed & Kept & Stocks & Weekends & From \\", r"\midrule"]
    for _, r in Rall.iterrows():
        v = [k for k, n in VENUES.items() if n == r.venue][0]
        kept = r.markets
        if v.startswith("dexevm_"):
            Pe = pd.read_csv(DATA / "dex_evm" / "pools.csv")
            listed, kept = int((Pe.chain == v.split("_")[1]).sum()), NPOOLS.get(v, 0)
        elif v.startswith("dex_"):
            Pd = pd.read_csv(DATA / "dex" / "pools.csv")
            listed, kept = int(Pd.apply(DEX_GROUPS[v], axis=1).sum()), NPOOLS.get(v, 0)
        else:
            listed = len(list((DATA / "venues" / v).glob("*.csv"))) if v != "kraken" else r.markets
        first = FIRST[v].strftime("%b %Y") if v in FIRST else "Aug 2025"
        lines.append(f"{r.venue} & {listed} & {kept} & {r.tickers_stock} & {r.weekends} & {first} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (RES / "tab_venuemkts.tex").write_text("\n".join(lines) + "\n")
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Weekend capture of single stocks by venue after the switch, on token-weekends priced by both the venue and the issuer: the venue's $\kappa$ and the difference issuer minus venue, 90\% bootstrap intervals in brackets. $n$: token-weekends at Sunday 20:00 and Monday 03:00.}",
             r"\label{tab:venues}", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{lrcccc}", r"\toprule",
             r" & & \multicolumn{2}{c}{Sunday 20:00} & \multicolumn{2}{c}{Monday 03:00} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Venue & $n$ & $\kappa$ & Issuer$-$venue & $\kappa$ & Issuer$-$venue \\", r"\midrule"]
    for _, r in R.iterrows():
        lines.append(f"{r.venue} & {int(r['Sun 20 mn'])}/{int(r['Mon 03 mn'])} & {f2(r['Sun 20 v'])} & {f2(r['Sun 20 d'])} & "
                     f"{f2(r['Mon 03 v'])} & {f2(r['Mon 03 d'])} \\\\")
        lines.append(f"\\multicolumn{{3}}{{l}}{{}} & {{\\scriptsize [{f2(r['Sun 20 dlo'])}, {f2(r['Sun 20 dhi'])}]}} & & "
                     f"{{\\scriptsize [{f2(r['Mon 03 dlo'])}, {f2(r['Mon 03 dhi'])}]}} \\\\[1pt]")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (RES / "tab_venues.tex").write_text("\n".join(lines) + "\n")
    (RES / "venue_numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")
    print(M)


if __name__ == "__main__":
    main()
