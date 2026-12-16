#!/usr/bin/env python3
"""
Which weekend price should an oracle or lender use for a tokenized stock?

For each token-weekend and several weekend hours we take every candidate reference price available at that
hour and score it against Monday's opening price of the underlying: the absolute log error in bp, and the
share of token-weekends on which the error exceeds a 2% haircut. Candidates:

  friday     Friday's close, carried
  futures    Friday's close moved by the E-mini S&P 500 futures return since Friday's close (a market factor;
             Nasdaq-100 futures for QQQ)
  kraken, bybit_x, mexc_on, hl_perp, dex, issuer, stock: one rule for every source, the median of its prices
             in the thirty minutes to the hour, or its last print in the two hours before if none

Output: results/orc_numbers.tex, results/tab_oracle.tex
"""
import numpy as np
import pandas as pd

import dex_analysis as X
import discovery_analysis as D
import stocks_analysis as S

M = {}
BASE = "close"      # "close": moves from the hour before Friday's 16:00 close; "fri20": from Friday 20:00, after the post-market
HOURS = [("satTwelve", "sat", 12), ("sunTwelve", "sun", 12), ("sunSeventeen", "sun", 17), ("sunNineteen", "sun", 19), ("sunTwentytwo", "sun", 22), ("monEight", "mon", 8)]
HOUR_LABEL = {"satTwelve": "Sat 12", "sunTwelve": "Sun 12", "sunSeventeen": "Sun 17", "sunNineteen": "Sun 19", "sunTwentytwo": "Sun 22", "monEight": "Mon 8"}
CAND = ["friday", "closesixteen", "futures", "futures_beta", "kraken", "bybit_x", "mexc_on", "mexc_x", "hl_perp", "dex", "issuer", "half_bybit", "loo_bybit", "fut_half_bybit", "loo_fut_bybit", "median_books", "half_median_books", "stock"]
MAIN = ["futures", "kraken", "bybit_x", "half_bybit", "loo_bybit", "half_median_books", "loo_fut_bybit"]   # scored on one common sample
NOFUT = ["kraken", "bybit_x", "half_bybit", "loo_bybit", "half_median_books"]                               # before the futures open

CAND_LABEL = {"friday": "Friday close", "futures": "Close moved by futures", "kraken": "Kraken xStocks", "bybit_x": "Bybit xStocks",
              "mexc_on": "MEXC Ondo", "hl_perp": "Hyperliquid perp", "dex": "Ethereum DEX", "issuer": "Issuer quote",
              "half_bybit": "Half of Bybit's move", "fut_half_bybit": "Futures plus half Bybit residual", "stock": "Underlying pre-market",
              "futures_beta": "Close moved by beta-futures", "loo_bybit": "Bybit's move, fitted weight", "closesixteen": "Friday 16:00 close",
              "loo_fut_bybit": "Futures and Bybit, fitted weights", "mexc_x": "MEXC xStocks",
              "median_books": "Median of four spot books", "half_median_books": "Half of the books' median move"}


def macro(k, v):
    M[("orcB" + k[3:]) if BASE == "fri20" else k] = v


def f(x, nd=0):
    return "--" if x is None or not np.isfinite(x) else f"{x:,.{nd}f}"


def main():
    global MAIN, NOFUT
    if BASE == "fri20":
        MAIN = ["closesixteen"] + MAIN; NOFUT = ["closesixteen"] + NOFUT
    df = S.primary()
    df_mid = S.add_mid(df, S.half_spreads(df, "1min"))
    kr = S.kraken()
    Tdex = X.load()
    Tdex = Tdex[(Tdex.chain == "eth") & Tdex.quote_symbol.isin(["USDC", "USDT", "USDon"])]
    series = D.load_series(df_mid, kr, Tdex)
    fut = S.futures()           # hourly ES and NQ, bar end
    spy = S.stock_daily("SPY").close
    rows, mrows = [], []
    for tk, ser in series.items():
        # market beta from daily returns over the sample, for the beta-adjusted futures candidate
        try:
            d_ = S.stock_daily(tk).close
            rr = pd.concat([np.log(d_).diff(), np.log(spy).diff()], axis=1, keys=["s", "m"]).dropna()
            beta = float(np.cov(rr.s, rr.m)[0, 1] / rr.m.var()) if len(rr) > 60 else 1.0
        except Exception:  # noqa: BLE001
            beta = 1.0
        try:
            cl = S.closures(S.stock_daily(tk))
        except Exception:  # noqa: BLE001
            continue
        cl = cl[(cl.t_close >= S.ACT_START) & (cl.t_open <= S.SAMPLE_END) & ((cl.open_day - cl.close_day).dt.days == 3)]
        fs = fut["QQQ"]["price"] if tk == "QQQ" else fut["SPY"]["price"]
        try:
            sh = S.stock_hourly(tk).close
        except Exception:  # noqa: BLE001
            sh = pd.Series(dtype=float)
        for _, c in cl.iterrows():
            # every price is relative to the same venue's price in the hour before the baseline, so that
            # dividend multipliers and venue-specific levels cancel; the target is the stock's Monday gap from
            # that baseline: Friday's 16:00 close, or Friday 20:00 after the post-market when BASE is "fri20"
            tb = c.t_close if BASE == "close" else D.ny(c.close_day, 20)
            if BASE == "close":
                gap = np.log(c.p_open / c.p_close)
            else:
                sh_ = sh[sh.index <= tb]
                if sh_.empty:
                    continue
                gap = np.log(c.p_open / sh_.iloc[-1])
            base = {}
            for k, s in ser.items():
                b = s[(s.index > tb - pd.Timedelta("1h")) & (s.index <= tb)]
                if len(b):
                    base[k] = b.median()
            fb = fs[(fs.index > tb - pd.Timedelta("1h" if BASE == "close" else "5h")) & (fs.index <= tb)]
            fbase = fb.iloc[-1] if len(fb) else np.nan     # in the 20:00 run this is the futures' 17:00 close
            for lab, day, hour in HOURS:
                h = D.ny({"sat": c.close_day + pd.Timedelta("1D"), "sun": c.open_day - pd.Timedelta("1D"), "mon": c.open_day}[day], hour)
                est = {"friday": 0.0}
                if BASE == "fri20":
                    est["closesixteen"] = np.log(c.p_close / sh_.iloc[-1])     # holding the 16:00 close instead of the 20:00 price
                fw = fs[(fs.index > h - pd.Timedelta("2h")) & (fs.index <= h)]
                if len(fw) and np.isfinite(fbase):
                    est["futures"] = np.log(fw.iloc[-1] / fbase)
                    est["futures_beta"] = beta * est["futures"]
                for k in ("kraken", "bybit_x", "mexc_on", "mexc_x", "hl_perp", "dex", "issuer", "stock"):
                    if k not in ser or k not in base:
                        continue
                    if k == "stock" and lab != "monEight":
                        continue
                    w = ser[k][(ser[k].index > h - pd.Timedelta("2h")) & (ser[k].index <= h)]
                    if len(w):
                        w30 = w[w.index > h - pd.Timedelta("30min")]
                        est[k] = np.log((w30.median() if len(w30) else w.iloc[-1]) / base[k])
                # a median across the spot books, harder to move than any one of them
                books = [est[k] for k in ("kraken", "bybit_x", "mexc_on", "mexc_x") if k in est]
                if len(books) >= 2:
                    est["median_books"] = float(np.median(books))
                    est["half_median_books"] = 0.5 * est["median_books"]
                # shrunk and combined estimators: the permanent share of a weekend move is about one half
                if "bybit_x" in est:
                    est["half_bybit"] = 0.5 * est["bybit_x"]
                    if "futures" in est:
                        est["fut_half_bybit"] = est["futures"] + 0.5 * (est["bybit_x"] - est["futures"])
                for k, m in est.items():
                    rows.append(dict(ticker=tk, weekend=c.close_day, hour=lab, cand=k, err=abs(m - gap) * 1e4, big=abs(m - gap) > 0.02,
                                     over=(m - gap) * 1e4, etf=tk in ("SPY", "QQQ")))   # over: mark above Monday's open, a lender's exposure
                mrows.append(dict(ticker=tk, weekend=c.close_day, hour=lab, gap=gap, bybit_x=est.get("bybit_x", np.nan),
                                  futures=est.get("futures", np.nan), etf=tk in ("SPY", "QQQ")))
    E = pd.DataFrame(rows)
    # leave-one-weekend-out shrinkage: regress the gap on Bybit's move (and on the futures and Bybit) across the
    # other weekends, apply the fitted weights to the held-out weekend
    M_ = pd.DataFrame(mrows)
    extra = []
    for hr, x in M_.groupby("hour"):
        for wk in x.weekend.unique():
            tr, te = x[x.weekend != wk], x[x.weekend == wk]
            t1 = tr.dropna(subset=["bybit_x"]); e1 = te.dropna(subset=["bybit_x"])
            if len(t1) >= 30 and len(e1):
                w = np.linalg.lstsq(np.c_[t1.bybit_x], t1.gap, rcond=None)[0][0]
                for _, r in e1.iterrows():
                    m = w * r.bybit_x
                    extra.append(dict(ticker=r.ticker, weekend=wk, hour=hr, cand="loo_bybit", err=abs(m - r.gap) * 1e4, big=abs(m - r.gap) > 0.02, over=(m - r.gap) * 1e4, etf=r.etf, w=w))
            t2 = tr.dropna(subset=["bybit_x", "futures"]); e2 = te.dropna(subset=["bybit_x", "futures"])
            if len(t2) >= 30 and len(e2):
                w2 = np.linalg.lstsq(np.c_[t2.futures, t2.bybit_x], t2.gap, rcond=None)[0]
                for _, r in e2.iterrows():
                    m = w2[0] * r.futures + w2[1] * r.bybit_x
                    extra.append(dict(ticker=r.ticker, weekend=wk, hour=hr, cand="loo_fut_bybit", err=abs(m - r.gap) * 1e4, big=abs(m - r.gap) > 0.02, over=(m - r.gap) * 1e4, etf=r.etf, w=w2[1], wf=w2[0]))
    X_ = pd.DataFrame(extra)
    for (hr, k), x in X_.groupby(["hour", "cand"]):
        macro(f"orcW{''.join(p.capitalize() for p in k.split('_'))}{hr[0].upper() + hr[1:]}", f(x.w.mean(), 2))
        if "wf" in x and x.wf.notna().any():
            macro(f"orcWf{''.join(p.capitalize() for p in k.split('_'))}{hr[0].upper() + hr[1:]}", f(x.wf.mean(), 2))
    E = pd.concat([E, X_.drop(columns=[c for c in ("w", "wf") if c in X_])], ignore_index=True)
    E.to_csv(S.RES / ("oracle_panel.csv.gz" if BASE == "close" else "oracle_panel_b.csv.gz"), index=False)
    # score each candidate on the token-weekends where it exists and where Friday's close also scores (always)
    g = E.groupby(["hour", "cand"]).agg(mae=("err", "mean"), med=("err", "median"), big=("big", "mean"), n=("err", "size")).reset_index()
    # paired comparison with Friday's close on the same token-weekends, bootstrap over weekends
    rng = np.random.default_rng(0)
    fr = E[E.cand == "friday"].set_index(["ticker", "weekend", "hour"])[["err", "big"]]
    paired = []
    for (hr, k), x in E[E.cand != "friday"].groupby(["hour", "cand"]):
        xi = x.set_index(["ticker", "weekend", "hour"])[["err", "big"]]
        both = xi.join(fr, rsuffix="_f").dropna()
        if len(both) < 10 or both.index.get_level_values("weekend").nunique() < 5:
            continue
        both = both.reset_index()
        both["d"] = both.err - both.err_f
        both["db"] = both.big.astype(float) - both.big_f.astype(float)
        wk = both.weekend.unique()
        g_ = both.groupby("weekend")[["d", "db"]].mean()
        draws = np.array([g_.loc[rng.choice(wk, len(wk))].mean().values for _ in range(1000)])
        paired.append(dict(hour=hr, cand=k, diff=g_.d.mean(), lo=np.percentile(draws[:, 0], 2.5), hi=np.percentile(draws[:, 0], 97.5),
                           dbig=100 * g_.db.mean(), blo=100 * np.percentile(draws[:, 1], 2.5), bhi=100 * np.percentile(draws[:, 1], 97.5),
                           n=len(both), nw=len(wk), mae=both.err.mean(), mae_f=both.err_f.mean()))
    Pd = pd.DataFrame(paired)
    # common sample: token-weekends on which every main candidate exists at that hour
    crow = []
    for hr in [h for h, _, _ in HOURS]:
        x = E[E.hour == hr]
        main_h = MAIN if hr not in ("satTwelve", "sunTwelve", "sunSeventeen") else NOFUT
        keys = None
        for k in main_h + ["friday"]:
            kk = set(map(tuple, x[x.cand == k][["ticker", "weekend"]].values))
            keys = kk if keys is None else keys & kk
        if not keys or len(keys) < 10:
            continue
        xc = x[x[["ticker", "weekend"]].apply(tuple, axis=1).isin(keys)]
        frc = xc[xc.cand == "friday"].set_index(["ticker", "weekend"]).err
        for k in main_h + ["friday"]:
            xi = xc[xc.cand == k].set_index(["ticker", "weekend"]).err
            d = (xi - frc.reindex(xi.index)).reset_index()
            d.columns = ["ticker", "weekend", "d"]
            g_ = d.groupby("weekend").d.mean(); wk = d.weekend.unique()
            dr = [g_.loc[rng.choice(wk, len(wk))].mean() for _ in range(1000)]
            # squared error: difference in mean squared error, bootstrapped over weekends, reported as RMSE difference
            sq = pd.DataFrame({"c": xi ** 2, "f": frc.reindex(xi.index) ** 2}).reset_index()
            gs = sq.groupby("weekend")[["c", "f"]].mean()
            def rmsed(idx):
                m = gs.loc[idx].mean()
                return np.sqrt(m.c) - np.sqrt(m.f)
            drs = [rmsed(rng.choice(wk, len(wk))) for _ in range(1000)]
            crow.append(dict(hour=hr, cand=k, diff=g_.mean(), lo=np.percentile(dr, 2.5), hi=np.percentile(dr, 97.5), n=len(d), nw=len(wk),
                             mae=xi.mean(), q95=xi.quantile(0.95), rdiff=rmsed(wk), rlo=np.percentile(drs, 2.5), rhi=np.percentile(drs, 97.5)))
    Cd = pd.DataFrame(crow)
    for _, r in Cd.iterrows():
        key = f"orcC{''.join(p.capitalize() for p in r.cand.split('_'))}{r.hour[0].upper() + r.hour[1:]}"
        macro(key, f(r["diff"])); macro(key + "Lo", f(r.lo)); macro(key + "Hi", f(r.hi)); macro(key + "N", f"{int(r.n)}"); macro(key + "NW", f"{int(r.nw)}")
        macro(key + "Mae", f(r.mae)); macro(key + "Q", f(r.q95))
        macro(key + "R", f(r.rdiff)); macro(key + "RLo", f(r.rlo)); macro(key + "RHi", f(r.rhi))
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             (r"\caption{Weekend reference prices against Monday's open, on a sample common to every row within each hour. First rows: mean absolute error of Friday's close in bp and sample sizes. Other rows: difference from it in bp; $^*$ 95\% interval excludes zero.}" if BASE == "close" else
              r"\caption{The same evaluation with moves measured from Friday 20:00. Differences from the 20:00 price in bp; $^*$ 95\% interval excludes zero.}"),
             (r"\label{tab:oracle}" if BASE == "close" else r"\label{tab:oracleb}"), r"\setlength{\tabcolsep}{1.5pt}", r"\begin{tabular}{l" + "r" * len(HOURS) + "}", r"\toprule",
             "Reference & " + " & ".join(HOUR_LABEL[h] for h, _, _ in HOURS) + r" \\", r"\midrule"]
    def ccell(hr, k, col="diff"):
        r = Cd[(Cd.hour == hr) & (Cd.cand == k)]
        if not len(r):
            return "--"
        if col == "mae":
            return f(r.mae.iloc[0])
        if col == "n":
            return f"{int(r.n.iloc[0])} / {int(r.nw.iloc[0])}"
        star = "$^*$" if (r.lo.iloc[0] > 0 or r.hi.iloc[0] < 0) else ""
        return f"{r['diff'].iloc[0]:+.0f}{star}"
    lines.append(("Friday close, error & " if BASE == "close" else "Friday 20:00 price, error & ") + " & ".join(ccell(h, "friday", "mae") for h, _, _ in HOURS) + r" \\")
    lines.append("Token-weekends / weekends & " + " & ".join(ccell(h, "friday", "n") for h, _, _ in HOURS) + r" \\")
    lines.append(r"\multicolumn{" + str(1 + len(HOURS)) + r"}{l}{\emph{Difference from " + ("Friday's close" if BASE == "close" else "the Friday 20:00 price") + r"}} \\")
    for k in MAIN:
        lines.append(f"{CAND_LABEL[k]} & " + " & ".join(ccell(h, k) for h, _, _ in HOURS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (S.RES / ("tab_oracle.tex" if BASE == "close" else "tab_oracle_b.tex")).write_text("\n".join(lines) + "\n")
    # the thin sources on their own pairs go to the appendix table
    for lab_, sub in (("Etf", E[E.etf]), ("Stk", E[~E.etf])):
        fr_ = sub[sub.cand == "friday"].set_index(["ticker", "weekend", "hour"])[["err"]]
        for (hr, k), x in sub[sub.cand != "friday"].groupby(["hour", "cand"]):
            both = x.set_index(["ticker", "weekend", "hour"])[["err"]].join(fr_, rsuffix="_f").dropna().reset_index()
            if len(both) < 10 or both.weekend.nunique() < 5:
                continue
            both["d"] = both.err - both.err_f
            g_ = both.groupby("weekend").d.mean(); wk = both.weekend.unique()
            dr = [g_.loc[rng.choice(wk, len(wk))].mean() for _ in range(1000)]
            key = f"orcDiff{''.join(p.capitalize() for p in k.split('_'))}{hr[0].upper() + hr[1:]}{lab_}"
            macro(key, f(g_.mean())); macro(key + "Lo", f(np.percentile(dr, 2.5))); macro(key + "Hi", f(np.percentile(dr, 97.5))); macro(key + "N", f"{len(both)}")
    def cell(r, key, lo, hi, nd=0):
        v = r[key].iloc[0]
        star = "$^*$" if (r[lo].iloc[0] > 0 or r[hi].iloc[0] < 0) else ""
        return f"{v:+.{nd}f}{star}"
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\caption{Weekend reference prices against Monday's open, each candidate on its own token-weekends. Differences from Friday's close in bp; $^*$ 95\% interval excludes zero.}",
             r"\label{tab:oracleall}", r"\setlength{\tabcolsep}{1.5pt}", r"\begin{tabular}{l" + "r" * len(HOURS) + "}", r"\toprule",
             "Reference & " + " & ".join(HOUR_LABEL[h] for h, _, _ in HOURS) + r" \\", r"\midrule"]
    fr_row = [g[(g.hour == h) & (g.cand == "friday")] for h, _, _ in HOURS]
    lines.append("Friday close, error & " + " & ".join(f(r.mae.iloc[0]) if len(r) else "--" for r in fr_row) + r" \\")
    lines.append(r"\multicolumn{" + str(1 + len(HOURS)) + r"}{l}{\emph{Difference from Friday's close}} \\")
    for k in CAND[1:]:
        cells = []
        for h, _, _ in HOURS:
            r = Pd[(Pd.hour == h) & (Pd.cand == k)]
            if len(r):
                cells.append(cell(r, "diff", "lo", "hi"))
                key = f"orcDiff{''.join(p.capitalize() for p in k.split('_'))}{h[0].upper() + h[1:]}"
                macro(key, f(r["diff"].iloc[0])); macro(key + "Lo", f(r.lo.iloc[0])); macro(key + "Hi", f(r.hi.iloc[0]))
                macro(key + "N", f"{int(r.n.iloc[0])}"); macro(key + "NW", f"{int(r.nw.iloc[0])}")
                macro(key + "Big", f(r.dbig.iloc[0])); macro(key + "BigLo", f(r.blo.iloc[0])); macro(key + "BigHi", f(r.bhi.iloc[0]))
            else:
                cells.append("--")
        lines.append(f"{CAND_LABEL[k]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (S.RES / ("tab_oracle_all.tex" if BASE == "close" else "tab_oracle_all_b.tex")).write_text("\n".join(lines) + "\n")
    # breach of a 2% haircut: Friday's close share by hour, and the candidates' paired differences are in the macros
    for h, _, _ in HOURS:
        r = g[(g.hour == h) & (g.cand == "friday")]
        if len(r):
            macro(f"orcFridayBig{h[0].upper() + h[1:]}", f(100 * r.big.iloc[0]))
    # best candidate by hour
    for h, _, _ in HOURS:
        r = g[(g.hour == h) & (g.n >= 10)]
        if len(r):
            b = r.sort_values("mae").iloc[0]
            macro(f"orcBest{h[0].upper() + h[1:]}", CAND_LABEL[b.cand]); macro(f"orcBest{h[0].upper() + h[1:]}Mae", f(b.mae))
    (S.RES / ("orc_numbers.tex" if BASE == "close" else "orcb_numbers.tex")).write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")
    print(g.pivot(index="cand", columns="hour", values="mae").round(0))
    print(g.pivot(index="cand", columns="hour", values="n"))
    print(Pd.round(1).to_string(index=False))


if __name__ == "__main__":
    import sys
    BASE = "fri20" if "fri20" in sys.argv[1:] else "close"
    main()
