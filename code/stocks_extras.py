#!/usr/bin/env python3
"""
Supporting tables and figures for the tokenized-stock paper that do not change the headline estimates:
data summary, an example weekend, the 12 July crossed-quote episode, the crossed-quote regression table,
half-spreads by session and chain, and appendix material (contracts, token list, attestation lifetimes,
event-time coefficients, secondary tests, full-sample capture curves).

Reads the processed primary trades and Kraken trades, and results/stk_numbers.tex for numbers produced by
code/stocks_analysis.py. Output: results/stk_extra.tex (macros), results/tab_*.tex, results/fig_*.pdf.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stocks_analysis as S  # noqa: E402

RES = S.RES
NY = S.NY
M = {}


def macro(k, v):
    M[k] = v


def numbers():
    """Macros already written by stocks_analysis.py."""
    out = {}
    for line in (RES / "stk_numbers.tex").read_text().splitlines():
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def fmt(x, nd=1):
    return "--" if x is None or not np.isfinite(x) else f"{x:,.{nd}f}"


# ---------------------------------------------------------------- body: data summary
def tab_data(df, kr, sec):
    rows = []
    for ch, name in (("eth", "Ethereum"), ("bsc", "BNB Chain")):
        z = df[df.chain == ch]
        post = z[(z.time > S.ENGINE_START) & S.dark(z.time)]
        rows.append((f"Ondo, {name}", z.time.min().strftime("%b %y") + "--" + z.time.max().strftime("%b %y"),
                     f"{len(z):,}", f"{z.usd.sum() / 1e9:.2f}", f"{z.ticker.nunique()}", f"{len(post):,}"))
    k = pd.concat([x.assign(tk=t) for t, x in kr.items()])
    k = k.reset_index()
    rows.append(("Kraken xStocks", k.time.min().strftime("%b %y") + "--" + k.time.max().strftime("%b %y"),
                 f"{len(k):,}", f"{k.usd.sum() / 1e9:.2f}", f"{k.tk.nunique()}",
                 f"{int((S.dark(k.time) & (k.time > S.ENGINE_START)).sum()):,}"))
    rows.append(("Ondo secondary, Eth.", sec.time.min().strftime("%b %y") + "--" + sec.time.max().strftime("%b %y"),
                 f"{len(sec):,}", f"{(sec.usd * sec.w).sum() / 1e9:.2f}", f"{sec.ticker.nunique()}",
                 f"{int((S.dark(sec.time) & (sec.time > S.ENGINE_START)).sum()):,}"))
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Data. Value in \$ billion; tokens are markets for the hourly sources. Dark: dark-window trades after 19 June 2026.}",
             r"\label{tab:data}", r"\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Source & Period & Trades & \$bn & Tokens & Dark \\", r"\midrule"]
    for r in rows:
        lines.append(" & ".join(r) + r" \\")
    # other chains and venues (code/solana_primary.py, code/dex_evm.py, code/venue_analysis.py)
    # the Solana sample (code/solana_primary.py) enters no result in the paper and is left out of the table
    if (S.DATA / "dex_evm" / "dex_trades.csv.gz").exists():
        import dex_analysis
        z = dex_analysis.load()
        lines.append(f"Ethereum DEXs & {z.time.min():%b %y}--{z.time.max():%b %y} & {len(z):,} & "
                     f"{z.usd.sum() / 1e9:.2f} & {z.ticker.nunique()} & {int((z.dark & z.post).sum()):,} \\\\")
    vc = RES / "venue_capture.csv"
    hourly = []
    if vc.exists():
        V = pd.read_csv(vc).set_index("venue")
        cex = sum(int(V.markets.get(k, 0)) for k in ("Bybit, xStocks", "Gate, xStocks", "MEXC, xStocks", "Gate, Ondo", "MEXC, Ondo"))
        hourly = [("CEXs, hourly", cex), ("Perpetuals, hourly", int(V.markets.get("Hyperliquid perps", 0))),
                  ("Other DEXs, hourly", int(re.search(r"vnPools\}\{(\d+)", (RES / "venue_numbers.tex").read_text()).group(1)))]
    lines += [r"\midrule"] + [f"{a} & Jun 25--Oct 26 & & & {b} & \\\\" for a, b in hourly if b]
    lines += [r"\midrule",
              r"ES, NQ futures & 2 years & & & 2 & \\",
              f"Stocks and ETFs & 2 years & & & {len([f for f in (S.DATA / 'stocks').glob('*_1d.json') if '=F' not in f.name])} & \\\\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (RES / "tab_data.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- body: example weekend
def fig_example(df_mid, kr, tk="NVDA"):
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import palette as Pl
    Pl.setup()
    cl = S.closures(S.stock_daily(tk))
    cl = cl[S.is_post(cl.t_close) & ((cl.open_day - cl.close_day).dt.days == 3)]
    q = df_mid[df_mid.ticker == tk].set_index("time").sort_index()
    k = kr[tk]["price"]
    best, score = None, -1
    for _, c in cl.iterrows():   # the weekend with the most issuer quotes in the dark window
        n = ((q.index > c.t_close) & (q.index < c.t_open) & S.dark(pd.Series(q.index, index=q.index)).values).sum()
        if n > score:
            best, score = c, n
    c = best
    a, b = c.t_close - pd.Timedelta("2h"), c.t_open + pd.Timedelta("1h")
    qq = q[(q.index > a) & (q.index < b)]
    B = S.window(q, c.t_close, "1h")["mid"].median()
    kk = k[(k.index > a) & (k.index < b)]
    Bk = k[(k.index > c.t_close - pd.Timedelta("1h")) & (k.index <= c.t_close)].median()
    fig, ax = plt.subplots(figsize=(Pl.COL_W, 1.8))
    t0 = c.t_close + S.DARK_START
    t1 = pd.Timestamp(c.open_day.year, c.open_day.month, c.open_day.day, tz=NY) - pd.Timedelta("4h")
    ax.axvspan(t0, t1.tz_convert("UTC"), color=Pl.GREY, alpha=0.12, lw=0)
    ax.plot(kk.index, (np.log(kk / Bk)) * 1e4, color=Pl.AMBER, lw=0.6, label="Kraken xStocks")
    qm = (np.log(qq["mid"] / B) * 1e4).resample("10min").median().dropna()
    ax.plot(qm.index, qm.values, color=Pl.NAVY, lw=0.9, label="Ondo quote (mid)")
    ax.axhline(np.log(c.p_open / c.p_close) * 1e4, color=Pl.RED, lw=0.8, ls="--", label="Monday open")
    ax.axhline(0, color=Pl.INK, lw=0.4)
    ax.set_ylabel("bp from Friday close")
    ticks = [c.t_close + S.DARK_START + pd.Timedelta(days=d) for d in range(3)]  # noqa
    ax.set_xticks(ticks)
    ax.set_xticklabels(["Fri 20:00", "Sat 20:00", "Sun 20:00"])
    ax.legend(loc="upper left", fontsize=5.8)
    fig.savefig(RES / "fig_example.pdf")
    plt.close(fig)
    macro("exTicker", tk)
    macro("exWeekend", c.close_day.strftime("%-d %B"))
    macro("exGap", fmt(np.log(c.p_open / c.p_close) * 1e4, 0))
    macro("exQuotes", f"{int(score):,}")


# ---------------------------------------------------------------- body: 12 July episode
def fig_episode(df):
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import palette as Pl
    Pl.setup()
    a = pd.Timestamp("2026-07-12 19:30", tz=NY).tz_convert("UTC")
    b = pd.Timestamp("2026-07-12 23:00", tz=NY).tz_convert("UTC")
    x = df[(df.time >= a) & (df.time <= b)]
    top = x.groupby("ticker").size().sort_values(ascending=False).index[0]
    z = x[x.ticker == top].set_index("time").sort_index()
    m = z[z.side == 0]["price"].resample("2min").min()
    r = z[z.side == 1]["price"].resample("2min").max()
    fig, ax = plt.subplots(figsize=(Pl.COL_W, 1.7))
    ax.plot(m.index, m.values, color=Pl.GREEN, lw=0.9, marker="o", ms=1.4, label="lowest mint price")
    ax.plot(r.index, r.values, color=Pl.RED, lw=0.9, marker="o", ms=1.4, label="highest redemption price")
    j = pd.concat([m, r], axis=1, keys=["m", "r"]).dropna()
    cr = j[j.m < j.r]
    ax.fill_between(cr.index, cr.m, cr.r, color=Pl.RED, alpha=0.25, lw=0, step="mid")
    ax.axvline(pd.Timestamp("2026-07-12 20:00", tz=NY).tz_convert("UTC"), color=Pl.INK, lw=0.6, ls=":")
    ax.text(pd.Timestamp("2026-07-12 20:02", tz=NY).tz_convert("UTC"), ax.get_ylim()[1], " overnight\n session opens",
            fontsize=5.5, va="top")
    ax.set_ylabel(f"{top}on price (\\$)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=NY))
    ax.legend(loc="lower left", fontsize=5.8)
    fig.savefig(RES / "fig_episode.pdf")
    plt.close(fig)
    macro("epTicker", top)
    macro("epTrades", f"{len(z):,}")
    macro("epCrossedBins", f"{len(cr)}")
    macro("epGapMax", fmt((np.log(j.r / j.m) * 1e4).max(), 0))
    rr = z[z.side == 1]["price"]
    rr = rr[rr.index >= pd.Timestamp("2026-07-12 20:00", tz=NY).tz_convert("UTC")]
    flat = rr.round(2) == rr.round(2).mode().iloc[0]
    macro("epStuckPrice", f"{rr.round(2).mode().iloc[0]:,.2f}")
    macro("epStuckMin", f"{(rr[flat].index.max() - rr[flat].index.min()).total_seconds() / 60:.0f}")
    macro("epStuckN", f"{int(flat.sum()):,}")
    mm_ = z[z.side == 0]["price"]
    mm_ = mm_[mm_.index >= rr[flat].index.min()]
    macro("epMintDrop", fmt(np.log(mm_.iloc[-1] / mm_.iloc[0]) * 1e4, 0))


# ---------------------------------------------------------------- body: crossed-quote regression table
def tab_crossed(df):
    TA = S.crossed_trades(df, start=df.time.min() - pd.Timedelta("1s"))
    E = S.episodes(TA[TA.post])
    big = E.iloc[0]
    ep = (TA.time >= big.start) & (TA.time <= big.end)
    A = TA[TA.overlap & ~ep].copy()
    A["lb"] = pd.cut(A.lag, [-1, 2, 5, 10, 20, 30], labels=["0-2", "2-5", "5-10", "10-20", "20-30"])
    A["y"] = A.cross.astype(float) * 100
    A["o"] = A.open.astype(float)
    A["pl"] = A.placebo.astype(float)
    A["tk"], A["d"] = A.asset, A.day.astype(str)
    lags = []
    for lb, nm in (("2-5", "A"), ("5-10", "B"), ("10-20", "C"), ("20-30", "D")):
        A[f"l{nm}"] = (A.lb == lb).astype(float)
        lags.append(f"l{nm}")
    A["eth"] = (A.chain == "eth").astype(float)
    specs = [("All", A), ("Before switch", A[~A.post]), ("After switch", A[A.post]),
             ("Same user", A[A.same_user]), ("Ethereum", A[A.chain == "eth"]), ("BNB Chain", A[A.chain == "bsc"])]
    cols = []
    for name, D in specs:
        xs = ["o", "pl"] + [l for l in lags if D[l].sum() > 0]
        m = S.fe_ols(D, "y", xs)
        cols.append((name, m, len(D), D.cross.mean() * 100))
    for name, m, n, mean in cols:   # the text quotes these, so it matches the table
        tag = {"All": "All", "Before switch": "Pre", "After switch": "Post", "Same user": "Same",
               "Ethereum": "Eth", "BNB Chain": "Bsc"}[name]
        for v, vn in (("o", "Open"), ("pl", "Pl")):
            M[f"tc{vn}{tag}"] = f"{m.params[v]:.2f}"
            M[f"tc{vn}{tag}SE"] = f"{m.bse[v]:.2f}"
        M[f"tcMean{tag}"] = f"{mean:.2f}"
    rows = [("Opening hour", "o"), ("Placebo hour", "pl"), ("Lag 2--5 s", "lA"), ("Lag 5--10 s", "lB"),
            ("Lag 10--20 s", "lC"), ("Lag 20--30 s", "lD")]
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\caption{Crossed quotes: linear probability in percentage points that a trade crosses a still-valid opposite attestation, relative to pairs signed within 2~s and to other hours. Same user: both attestations signed for one user. Token and day fixed effects, day-clustered standard errors in parentheses. Largest episode excluded.}",
             r"\label{tab:crossed}", r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             " & " + " & ".join(c[0] for c in cols) + r" \\", r"\midrule"]
    for lab, v in rows:
        b = [f"{c[1].params[v]:.2f}" if v in c[1].params else "--" for c in cols]
        se = [f"({c[1].bse[v]:.2f})" if v in c[1].params else "" for c in cols]
        lines.append(lab + " & " + " & ".join(b) + r" \\")
        lines.append(" & " + " & ".join(se) + r" \\")
    lines += [r"\midrule", "Mean crossed (\\%) & " + " & ".join(f"{c[3]:.2f}" for c in cols) + r" \\",
              "Trades & " + " & ".join(f"{c[2]:,}" for c in cols) + r" \\", r"\bottomrule", r"\end{tabular}",
              r"\end{table*}"]
    (RES / "tab_crossed.tex").write_text("\n".join(lines) + "\n")
    # monthly table for appendix
    mm = A.groupby("month").agg(trades=("cross", "size"), crossed=("cross", "sum"), rate=("cross", "mean"),
                                same=("same_user", "mean"), users=("user_id", "nunique"))
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small",
             r"\caption{Crossed quotes by month: trades with a valid opposite attestation, crossed trades, rate, share of these trades with the same user on both sides, distinct users. Largest episode excluded.}",
             r"\label{tab:crossmonth}", r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Month & Trades & Crossed & Rate & Same-user pairs & Users \\", r"\midrule"]
    for mo, r in mm.iterrows():
        lines.append(f"{mo} & {int(r.trades):,} & {int(r.crossed):,} & {r.rate * 100:.2f} & {r.same * 100:.0f} & {int(r.users)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (RES / "tab_crossmonth.tex").write_text("\n".join(lines) + "\n")
    # lifetime distribution figure
    return TA


# ---------------------------------------------------------------- body: half-spreads by session and chain
def tab_spread(df):
    out = []
    for ch, name in (("eth", "Ethereum"), ("bsc", "BNB Chain"), (None, "Both")):
        d = df if ch is None else df[df.chain == ch]
        Sx = S.half_spreads(d, "1min")
        Sx = Sx[Sx.time.dt.tz_convert(NY).dt.date != pd.Timestamp("2026-07-12").date()]
        row = [name]
        for pp in (False, True):
            for sess in ("regular", "extended", "weekend"):
                z = Sx[(Sx.post == pp) & (Sx.session == sess)]
                row.append(f"{z.hs.median() * 1e4:.1f}" if len(z) >= 30 else "--")
        n = len(Sx[Sx.post & (Sx.session == "weekend")])
        row.append(f"{n:,}")
        out.append(row)
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Ondo's median half-spread in bp by session, before and after weekend quoting began, from mints and redemptions of the same token within one minute. 12 July excluded. $n$: dark-window pairs after.}",
             r"\label{tab:spread}", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lccccccr}", r"\toprule",
             r" & \multicolumn{3}{c}{Before} & \multicolumn{3}{c}{After} & \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Chain & Reg. & Ext. & Dark & Reg. & Ext. & Dark & $n$ \\", r"\midrule"]
    for r in out:
        lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (RES / "tab_spread.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- appendix
def tab_contracts():
    rows = [("GMTokenManager (Eth.)", "0x2c15...5C8c", "TradeExecuted, IssuanceHoursSet"),
            ("GMTokenManager (BNB)", "0x91f8...B299", "TradeExecuted"),
            ("IssuanceHours, 24/5", "0xe59d...3c52", "SetTimezoneOffset"),
            ("IssuanceHoursAlwaysOpen", "0x5c8a...1c32", "--"),
            ("IssuanceHoursStub (Aug 2025)", "0x8dd6...3c52", "--"),
            ("USDon", "0xAcE8...19F1", "Transfer"),
            ("Ondo resolver", "0xf813...80B3", "--")]
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small",
             r"\caption{Contracts read, on Ethereum unless noted. Addresses abbreviated.}",
             r"\label{tab:contracts}", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{l l >{\raggedright\arraybackslash}p{0.30\columnwidth}}", r"\toprule", r"Contract & Address & Events used \\", r"\midrule"]
    for r in rows:
        lines.append(" & ".join(r).replace("_", r"\_") + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (RES / "tab_contracts.tex").write_text("\n".join(lines) + "\n")


def tab_tokens(df, n=20):
    g = df.groupby("ticker").agg(trades=("usd", "size"), usd=("usd", "sum"))
    eth = df[df.chain == "eth"].groupby("ticker").size()
    bsc = df[df.chain == "bsc"].groupby("ticker").size()
    dk = df[(df.time > S.ENGINE_START) & S.dark(df.time)].groupby("ticker").size()
    g = g.assign(eth=eth, bsc=bsc, dark=dk).fillna(0).sort_values("usd", ascending=False).head(n)
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small",
             rf"\caption{{The {n} largest tokens by primary value: trades on each chain, value in \$ million, and dark-window trades after weekend quoting began.}}",
             r"\label{tab:tokens}", r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Ticker & Ethereum & BNB Chain & Value & Dark, post \\", r"\midrule"]
    for tk, r in g.iterrows():
        lines.append(f"{tk} & {int(r.eth):,} & {int(r.bsc):,} & {r.usd / 1e6:,.0f} & {int(r.dark):,} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (RES / "tab_tokens.tex").write_text("\n".join(lines) + "\n")


def fig_ttl(df):
    import matplotlib.pyplot as plt
    import palette as Pl
    Pl.setup()
    fig, axes = plt.subplots(1, 2, figsize=(Pl.COL_W, 1.4), sharey=True)
    for ax, (ch, name, col) in zip(axes, (("eth", "Ethereum", Pl.NAVY), ("bsc", "BNB Chain", Pl.AMBER))):
        r = (df[df.chain == ch].expiration - df[df.chain == ch].ts)
        c = r.value_counts(normalize=True).sort_index()
        ax.bar(c.index, c.values * 100, color=col, width=0.8)
        ax.set_title(name, loc="left")
        ax.set_xlabel("expiry $-$ execution (s)")
    axes[0].set_ylabel("% of trades")
    fig.savefig(RES / "fig_ttl.pdf")
    plt.close(fig)


def tab_tests(N):
    """Collect the secondary tests computed by stocks_analysis.py into one appendix table."""
    for f in ("dex_numbers.tex", "venue_numbers.tex"):   # DEX and Gate noise tests reported in the text
        for line in (RES / f).read_text().splitlines():
            m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", line)
            if m:
                N.setdefault(m.group(1), m.group(2))
    g = N.get
    rows = [
        ("Activity DiD, dark share of trades (pp)", f"{g('didN')} ({g('didNSE')})", f"pre-trend $p$={g('didPreP')}; placebo {g('didPlacebo')} ({g('didPlaceboSE')})"),
        ("Activity DiD, dark share of value (pp)", f"{g('didUsd')} ({g('didUsdSE')})", ""),
        ("Noise DiD, Gate: Ondo tokens vs xStocks (bp)", f"{g('adidGate')}", f"[{g('adidGateLo')}, {g('adidGateHi')}]; placebo {g('adidPlacebo')}"),
        ("Noise DiD, Ethereum DEX pools vs Kraken (bp)", f"{g('dexNoiseDiD')}", f"[{g('dexNoiseDiDLo')}, {g('dexNoiseDiDHi')}]"),
        ("Noise DiD, sampled secondary trades vs Kraken (bp)", f"{g('noiseDiD')}", f"[{g('noiseDiDLo')}, {g('noiseDiDHi')}]"),
        ("Distance to band, sampled secondary trades, open hours before/after (bp)", f"{g('bandPreOpenMed')} / {g('bandPostOpenMed')}", f"dark after {g('bandPostDarkMed')}; inside {g('bandPostDarkIn')}\\%"),
        ("Lead-lag, issuer on Kraken lags", f"{g('llQonK')} ({g('llQonKSE')})", f"$n$={g('llN')}"),
        ("Lead-lag, Kraken on issuer lags", f"{g('llKonQ')} ({g('llKonQSE')})", ""),
        ("Stale quote, futures window (bp/weekend)", f"{g('fwGainLaterWk')}", f"$p$={g('fwGainLaterP')}, {g('fwGainLaterNWk')} weekends"),
        ("Stale quote, marked at Monday open", f"{g('fwGainOpenWk')}", f"$p$={g('fwGainOpenP')}"),
        ("Kraken-direction gain, single stocks (bp)", f"{g('optMonday')}", f"[{g('optMondayLo')}, {g('optMondayHi')}]"),
        ("Issuer markout, dark window (bp)", f"{g('moIssuer')}", f"[{g('moIssuerLo')}, {g('moIssuerHi')}]"),
        ("Flow sign agreement with gap (\\%)", f"{g('stkFlowHit')}", f"[{g('stkFlowHitLo')}, {g('stkFlowHitHi')}]"),
        ("Flow regression, scaled gap on net flow", f"{g('flowB')} ({g('flowSE')})", f"MDE {g('flowMDE')} s.d."),
        ("Spread slope on gap volatility (bp/100bp)", f"{g('hsTkSlope')} ({g('hsTkSlopeSE')})", f"{g('hsTkN')} contracts"),
    ]
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small",
             r"\caption{Secondary tests. Standard errors in parentheses, 95\% intervals in brackets.}",
             r"\label{tab:tests}", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{>{\raggedright\arraybackslash}p{0.50\columnwidth} l >{\raggedright\arraybackslash}p{0.26\columnwidth}}", r"\toprule", r"Test & Estimate & Detail \\", r"\midrule"]
    for r in rows:
        lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (RES / "tab_tests.tex").write_text("\n".join(lines) + "\n")


def tab_event(N):
    names = [("MFour", "$-16$ to $-13$"), ("MThree", "$-12$ to $-9$"), ("MTwo", "$-8$ to $-5$"),
             ("Zero", "0 to 3"), ("One", "4 to 7"), ("Two", "8 to 11"), ("Three", "12 or later")]
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\caption{Event-time coefficients of the activity difference-in-differences: dark-window share of Ondo's secondary trades minus Kraken's, in percentage points, relative to the four weeks before weekend quoting began. Week-clustered standard errors.}",
             r"\label{tab:event}", r"\begin{tabular}{lrr}", r"\toprule", r"Weeks relative to 19 June & Coefficient & s.e. \\", r"\midrule"]
    for k, lab in names:
        if f"didEv{k}" in N:
            lines.append(f"{lab} & {N[f'didEv{k}']} & {N.get(f'didEv{k}SE', '')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (RES / "tab_event.tex").write_text("\n".join(lines) + "\n")


def fig_capture_all(df_mid, kr):
    import matplotlib.pyplot as plt
    import palette as Pl
    Pl.setup()
    post = df_mid[df_mid.time > S.ENGINE_START]
    Q = S.hourly_panel(S.series_from(post, "mid"), "2h")
    cols = [f"{d} {h:02d}" for d, h in S.GRID]
    x = S.hour_axis()
    fig, ax = plt.subplots(figsize=(Pl.COL_W, 1.7))
    ax.axvspan(-72 + 20, -4, color=Pl.GREY, alpha=0.12, lw=0)
    for kd, col, lab in (("stock", Pl.NAVY, "single stocks"), ("other", Pl.GREEN, "other ETFs")):
        z = Q[Q.kind == kd]
        c = S.curves_for(z, cols, n_boot=300)
        m = np.isfinite(c["k"]) & (c["n"] >= 15)
        ax.plot(x[m], c["k"][m], color=col, marker="o", ms=1.6, label=f"Ondo, all {lab} ({z.ticker.nunique()})")
        ax.fill_between(x[m], c["lo"][m], c["hi"][m], color=col, alpha=0.12, lw=0)
    ax.axhline(0, color=Pl.INK, lw=0.4)
    ax.axhline(1, color=Pl.INK, lw=0.4, ls=":")
    ax.set_xticks([-52, -36, -24, -4, 9.5])
    ax.set_xticklabels(["Fri 20", "Sat 12", "Sun 0", "Sun 20", "Mon 9:30"])
    ax.set_xlim(-56, 10.5)
    ax.set_ylim(-0.4, 1.4)
    ax.set_ylabel("Share of weekend gap")
    ax.legend(loc="upper left", fontsize=5.8)
    fig.savefig(RES / "fig_capture_all.pdf")
    plt.close(fig)
    macro("capAllTokens", f"{Q.ticker.nunique()}")


def main():
    df = S.primary()
    Sx = S.half_spreads(df, "1min")
    df_mid = S.add_mid(df, Sx)
    kr = S.kraken()
    sec = S.secondary_ondo()
    N = numbers()
    tab_data(df, kr, sec)
    fig_example(df_mid, kr)
    fig_episode(df)
    tab_spread(df)
    tab_contracts()
    tab_tokens(df)
    fig_ttl(df)
    tab_tests(N)
    tab_event(N)
    fig_capture_all(df_mid, kr)
    tab_crossed(df)
    (RES / "stk_extra.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")
    print(M)


if __name__ == "__main__":
    main()
