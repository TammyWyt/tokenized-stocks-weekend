"""Lead-lag in the dark window without information shares.

For every token-weekend with Bybit's and MEXC's Ondo books (and Kraken, where present), fifteen-minute log returns on
the carried-forward grid of the dark window are regressed on the other venue's previous-interval return, in both
directions, controlling for the venue's own lag. A venue that follows has a positive loading on the other's lag; a
venue that leads does not. Pooled over token-weekends with a bootstrap over weekends. Also computed on the null paths of
is_montecarlo.py's calibrated leading-books design, where no venue leads. Writes results/ll_numbers.tex; run with
`ref` afterwards to append the reference-market loadings (overnight futures, pre-market stock), both directions.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import discovery_analysis as D  # noqa: E402
import stocks_analysis as S  # noqa: E402
import dex_analysis as X  # noqa: E402

PAIRS = [("mexc_on", "bybit_x"), ("bybit_x", "mexc_on"), ("mexc_on", "kraken"), ("kraken", "mexc_on"), ("bybit_x", "kraken"), ("kraken", "bybit_x")]
M = {}
rng = np.random.default_rng(11)


def f(x, nd=2):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def tag(v):
    return "".join(p.capitalize() for p in v.split("_"))


def loads(P, a, b):
    """Loading of venue a's return on venue b's lagged return, controlling a's own lag; returns (beta, n)."""
    if a not in P or b not in P:
        return None
    ra, rb = np.diff(P[a].values), np.diff(P[b].values)
    y, x1, x2 = ra[1:], rb[:-1], ra[:-1]
    ok = np.isfinite(y) & np.isfinite(x1) & np.isfinite(x2)
    if ok.sum() < 30 or np.var(x1[ok]) == 0:
        return None
    A = np.c_[np.ones(ok.sum()), x1[ok], x2[ok]]
    return np.linalg.lstsq(A, y[ok], rcond=None)[0][1]


def main():
    df = S.primary()
    df_mid = S.add_mid(df, S.half_spreads(df, "1min"))
    kr = S.kraken()
    T = X.load(); T = T[(T.chain == "eth") & T.quote_symbol.isin(["USDC", "USDT", "USDon"])]
    series = D.load_series(df_mid, kr, T)
    rows = []
    for tk, ser in series.items():
        cl = S.closures(S.stock_daily(tk))
        cl = cl[(cl.t_close >= S.ACT_START) & (cl.t_open <= S.SAMPLE_END) & ((cl.open_day - cl.close_day).dt.days == 3)]
        for _, c in cl.iterrows():
            t0, t1 = D.segment_bounds(c, "dark")
            P, _ = D.on_grid({k: ser[k] for k in ("bybit_x", "mexc_on", "kraken") if k in ser}, t0, t1, D.GRID)
            for a, b in PAIRS:
                r = loads(P, a, b)
                if r is not None:
                    rows.append(dict(ticker=tk, weekend=c.close_day, a=a, b=b, beta=r))
    R = pd.DataFrame(rows)
    R.to_csv(S.RES / "leadlag_panel.csv.gz", index=False)
    for a, b in PAIRS:
        z = R[(R.a == a) & (R.b == b)]
        g = z.groupby("weekend").beta.mean(); wk = g.index.values
        bs = [g.loc[rng.choice(wk, len(wk))].mean() for _ in range(1000)]
        key = f"ll{tag(a)}On{tag(b)}"
        M[key] = f(g.mean()); M[key + "Lo"] = f(np.percentile(bs, 2.5)); M[key + "Hi"] = f(np.percentile(bs, 97.5)); M[key + "N"] = f"{len(z)}"
        print(key, M[key], M[key + "Lo"], M[key + "Hi"], len(z))
    # the same loadings on the leading-books system's own token-weekends, the sample the null is calibrated on
    IS = pd.read_csv(S.RES / "is_panel.csv.gz")
    keys = IS[IS.seg == "fixed_leaders_dark"][["ticker", "weekend"]].drop_duplicates()
    keys["weekend"] = pd.to_datetime(keys.weekend)
    Rk = R.assign(weekend=pd.to_datetime(R.weekend)).merge(keys, on=["ticker", "weekend"])
    for a, b in PAIRS:
        z = Rk[(Rk.a == a) & (Rk.b == b)]
        g = z.groupby("weekend").beta.mean(); wk = g.index.values
        if len(wk) < 5:
            continue
        bs = [g.loc[rng.choice(wk, len(wk))].mean() for _ in range(1000)]
        key = f"llLead{tag(a)}On{tag(b)}"
        M[key] = f(g.mean()); M[key + "Lo"] = f(np.percentile(bs, 2.5)); M[key + "Hi"] = f(np.percentile(bs, 97.5)); M[key + "N"] = f"{len(z)}"
        print(key, M[key], M[key + "Lo"], M[key + "Hi"])
    # the same loadings on null paths (no venue leads) with the calibrated leading-books parameters
    import is_montecarlo as MC
    lead = [0.85, 1.00, 0.28]; noise = [4.0, 4.0, 6.0]; rhos = [0.0, 0.0, 0.5]
    nb = {p: [] for p in PAIRS}
    names = {0: "bybit_x", 1: "mexc_on", 2: "kraken"}
    for _ in range(300):
        P, _, _ = MC.simulate(lead, noise, 6, 184, rhos=rhos)
        P = P.rename(columns=names)
        for a, b in PAIRS:
            r = loads(P, a, b)
            if r is not None:
                nb[(a, b)].append(r)
    for a, b in PAIRS:
        M[f"ll{tag(a)}On{tag(b)}Null"] = f(np.mean(nb[(a, b)]))
        print("null", a, b, M[f"ll{tag(a)}On{tag(b)}Null"])
    (S.RES / "ll_numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")


if __name__ == "__main__" and not set(sys.argv[1:]) & {"ref", "wk", "refnull"}:
    main()


def reference():
    """Lead-lag when a reference market is open: the token venues on the futures' (overnight, index ETFs) and on the
    stock's (pre-market, single stocks) lagged five-minute returns, against the reverse direction."""
    df = S.primary()
    df_mid = S.add_mid(df, S.half_spreads(df, "1min"))
    kr = S.kraken()
    T = X.load(); T = T[(T.chain == "eth") & T.quote_symbol.isin(["USDC", "USDT", "USDon"])]
    series = D.load_series(df_mid, kr, T)
    rows = []
    for tk, ser in series.items():
        cl = S.closures(S.stock_daily(tk))
        cl = cl[(cl.t_close >= S.ACT_START) & (cl.t_open <= S.SAMPLE_END) & ((cl.open_day - cl.close_day).dt.days == 3)]
        for _, c in cl.iterrows():
            for seg, ref in (("overnight", "futures"), ("premarket", "stock")):
                if ref not in ser:
                    continue
                t0, t1 = D.segment_bounds(c, seg)
                sub = {k: (v[v.index > t0] if k == "stock" else v) for k, v in ser.items() if k in ("futures", "stock", "kraken", "bybit_x", "mexc_on", "issuer")}
                if seg == "premarket":
                    t0 = t0 + pd.Timedelta(D.GRID_FINE)
                P, _ = D.on_grid(sub, t0, t1, D.GRID_FINE)
                if ref not in P:
                    continue
                for v in ("kraken", "bybit_x", "mexc_on", "issuer"):
                    a = loads(P, v, ref); b = loads(P, ref, v)
                    if a is not None and b is not None:
                        rows.append(dict(seg=seg, weekend=c.close_day, venue=v, tok_on_ref=a, ref_on_tok=b))
    R = pd.DataFrame(rows)
    for seg, lab in (("overnight", "Fut"), ("premarket", "Pre")):
        z = R[R.seg == seg]
        for col, cl_ in (("tok_on_ref", "TokOnRef"), ("ref_on_tok", "RefOnTok")):
            g = z.groupby("weekend")[col].mean(); wk = g.index.values
            bs = [g.loc[rng.choice(wk, len(wk))].mean() for _ in range(1000)]
            key = f"llRef{lab}{cl_}"
            M[key] = f(g.mean()); M[key + "Lo"] = f(np.percentile(bs, 2.5)); M[key + "Hi"] = f(np.percentile(bs, 97.5))
        M[f"llRef{lab}N"] = f"{len(z)}"
        print(seg, M[f"llRef{lab}TokOnRef"], M[f"llRef{lab}TokOnRefLo"], M[f"llRef{lab}TokOnRefHi"], "reverse", M[f"llRef{lab}RefOnTok"], M[f"llRef{lab}RefOnTokLo"], M[f"llRef{lab}RefOnTokHi"], len(z))
    with open(S.RES / "ll_numbers.tex", "a") as fh:
        fh.write("\n".join(f"\\providecommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items()) if k.startswith("llRef")) + "\n")


if __name__ == "__main__" and "ref" in sys.argv[1:]:
    reference()


def weekday():
    """Validation where the leader is known: in regular hours, the token books' five-minute returns on the stock's
    previous return and the reverse, on the same days as the weekday information-share benchmark."""
    df = S.primary()
    df_mid = S.add_mid(df, S.half_spreads(df, "1min"))
    kr = S.kraken()
    T = X.load(); T = T[(T.chain == "eth") & T.quote_symbol.isin(["USDC", "USDT", "USDon"])]
    series = D.load_series(df_mid, kr, T)
    rows = []
    for tk, ser in series.items():
        if "stock" not in ser:
            continue
        st = ser["stock"]
        for day in pd.DatetimeIndex(st.index.tz_convert(S.NY).date).unique():
            day = pd.Timestamp(day)
            if day.dayofweek >= 5:
                continue
            t0, t1 = D.ny(day, 9.5), D.ny(day, 16)
            P, _ = D.on_grid({k: v for k, v in ser.items() if k in ("stock", "kraken", "bybit_x", "mexc_on", "issuer")}, t0, t1, D.GRID_FINE, min_updates=0.25)
            if "stock" not in P:
                continue
            for v in ("kraken", "bybit_x", "mexc_on", "issuer"):
                a = loads(P, v, "stock"); b = loads(P, "stock", v)
                if a is not None and b is not None:
                    rows.append(dict(day=day, venue=v, tok_on_ref=a, ref_on_tok=b))
    R = pd.DataFrame(rows)
    for col, cl_ in (("tok_on_ref", "TokOnRef"), ("ref_on_tok", "RefOnTok")):
        g = R.groupby("day")[col].mean(); wk = g.index.values
        bs = [g.loc[rng.choice(wk, len(wk))].mean() for _ in range(1000)]
        M[f"llRefWk{cl_}"] = f(g.mean()); M[f"llRefWk{cl_}Lo"] = f(np.percentile(bs, 2.5)); M[f"llRefWk{cl_}Hi"] = f(np.percentile(bs, 97.5))
    M["llRefWkN"] = f"{len(R)}"
    print("weekday", {k: v for k, v in M.items() if k.startswith("llRefWk")})
    with open(S.RES / "ll_numbers.tex", "a") as fh:
        fh.write("\n".join(f"\\providecommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items()) if k.startswith("llRefWk")) + "\n")


if __name__ == "__main__" and "wk" in sys.argv[1:]:
    weekday()


def refnull():
    """No-lead null for the reference-market lead-lag: the reference posts at every five-minute point with 0.5 bp noise,
    each token venue at its measured posting rate in the segment with i.i.d. noise of half its Roll spread there, all
    around one efficient price; loadings in both directions, averaged over the token venues."""
    import is_montecarlo as MC
    designs = {  # segment: (n points, efficient sd bp per 5 min, {venue: (posting, Roll bp)})
        "Fut": (96, 3, {"kraken": (0.31, 4), "issuer": (0.56, 4), "mexc_on": (0.99, 4)}),
        "Pre": (66, 8, {"kraken": (0.41, 4), "issuer": (0.32, 3), "bybit_x": (0.82, 4), "mexc_on": (0.98, 4)}),
        "Wk": (78, 8, {"kraken": (0.42, 1), "issuer": (0.51, 4), "bybit_x": (0.90, 6), "mexc_on": (0.99, 2)}),
    }
    for lab, (n, sd, vs) in designs.items():
        a_all, b_all = [], []
        for v, (lam, roll) in vs.items():
            for _ in range(200):
                P, _, _ = MC.simulate([0.999999, lam], [1.0, roll], sd, n, grid="5min")
                P.columns = ["ref", "tok"]
                a = loads(P, "tok", "ref"); b = loads(P, "ref", "tok")
                if a is not None and b is not None:
                    a_all.append(a); b_all.append(b)
        M[f"llRef{lab}TokOnRefNull"] = f(np.mean(a_all)); M[f"llRef{lab}RefOnTokNull"] = f(np.mean(b_all))
        print(lab, "null tok on ref %.2f, ref on tok %.2f" % (np.mean(a_all), np.mean(b_all)))
    with open(S.RES / "ll_numbers.tex", "a") as fh:
        fh.write("\n".join(f"\\providecommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items()) if k.endswith("Null") and k.startswith("llRef")) + "\n")


if __name__ == "__main__" and "refnull" in sys.argv[1:]:
    refnull()
