"""The perpetual's system on every weekend since its hourly history begins (23 March 2026, the API's limit).

The fifteen-minute perpetual bars start on 1 September 2026, so Section 5.1's perpetual system covers five weekends.
Hyperliquid's hourly bars (data/venues/hl_perp) reach back to March. Here the fixed system of the perpetual, Bybit's
and MEXC's Ondo books and Kraken is estimated on a 30-minute grid in the dark window on every such weekend, with the
perpetual's hourly closes carried forward, and the no-leader null of is_montecarlo.py is calibrated to the same
weekends and grid. Writes results/ph_numbers.tex.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import discovery_analysis as D  # noqa: E402
import stocks_analysis as S  # noqa: E402
import dex_analysis as X  # noqa: E402
import is_montecarlo as MC  # noqa: E402

GRID = "30min"
SYS = ["hl_perp", "bybit_x", "mexc_on", "kraken"]
M = {}


def f(x, nd=2):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def main():
    df = S.primary()
    df_mid = S.add_mid(df, S.half_spreads(df, "1min"))
    kr = S.kraken()
    T = X.load(); T = T[(T.chain == "eth") & T.quote_symbol.isin(["USDC", "USDT", "USDon"])]
    series = D.load_series(df_mid, kr, T)
    rows, vrows = [], []
    for tk, ser in series.items():
        p = S.DATA / "venues" / "hl_perp" / f"{tk}.csv"
        if not p.exists():
            continue
        h = pd.read_csv(p); h = h[h.qv > 0]
        ser = dict(ser)
        ser["hl_perp"] = pd.Series(h.close.values, index=pd.to_datetime(h.t, unit="s", utc=True)).sort_index()
        cl = S.closures(S.stock_daily(tk))
        cl = cl[(cl.t_close >= ser["hl_perp"].index[0]) & (cl.t_open <= S.SAMPLE_END) & ((cl.open_day - cl.close_day).dt.days == 3)]
        for _, c in cl.iterrows():
            t0, t1 = D.segment_bounds(c, "dark")
            P, upd = D.on_grid({k: ser[k] for k in SYS if k in ser}, t0, t1, GRID)
            if not all(k in P.columns for k in SYS):
                continue
            res = D.vecm_shares(P[SYS], lags=1)
            if res is None:
                continue
            for j, k in enumerate(SYS):
                rows.append(dict(ticker=tk, weekend=c.close_day, venue=k, mid=res["mid"][j], lo=res["lo"][j], hi=res["hi"][j], upd=upd[k]))
                q = P[k].values
                vrows.append(dict(ticker=tk, weekend=c.close_day, venue=k, vr2=D.variance_ratio(q, 2), vr6=D.variance_ratio(q, 6), sd=np.std(np.diff(q)) * 1e4))
    R, V = pd.DataFrame(rows), pd.DataFrame(vrows)
    R.to_csv(S.RES / "perp_hourly_panel.csv.gz", index=False)
    nw = R.weekend.nunique(); n = len(R) // len(SYS)
    M["phNW"] = f"{nw}"; M["phN"] = f"{n}"
    rng = np.random.default_rng(3)
    for k in SYS:
        tag = "".join(p_.capitalize() for p_ in k.split("_"))
        y = R[R.venue == k]
        g = y.groupby("weekend").mid.mean(); wk = g.index.values
        bs = [g.loc[rng.choice(wk, len(wk))].mean() for _ in range(1000)]
        M[f"ph{tag}"] = f(g.mean()); M[f"ph{tag}Lo"] = f(np.percentile(bs, 2.5)); M[f"ph{tag}Hi"] = f(np.percentile(bs, 97.5))
        M[f"ph{tag}BLo"] = f(y.lo.mean()); M[f"ph{tag}BHi"] = f(y.hi.mean()); M[f"ph{tag}Upd"] = f(y.upd.median())
    # calibrate the null to these weekends on the 30-minute grid: posting, VR at one and three hours, sd
    tg = {}
    for k in SYS:
        a = R[R.venue == k]; b = V[V.venue == k]
        tg[k] = (float(a.upd.median()), float(b.vr2.median()), float(b.vr6.median()), float(b.sd.median()))
    print("targets", {k: tuple(round(x, 2) for x in v) for k, v in tg.items()})

    def single(lam, nb, rho, sd_v, reps=30):
        out = []
        for _ in range(reps):
            P, _, _ = MC.simulate([lam], [nb], sd_v, 92, grid=GRID, rhos=[rho])
            q = P[0].values
            out.append((D.variance_ratio(q, 2), D.variance_ratio(q, 6), np.std(np.diff(q)) * 1e4))
        return np.nanmedian(np.array(out), axis=0)
    best_all = None
    for sd_v in (4, 6, 8, 10):
        cal, tot = {}, 0.0
        for k, (lam, t2, t6, tsd) in tg.items():
            best = None
            for rho in (0.0, 0.5, 0.8, 0.9, 0.95):
                for nb in (0.5, 1, 2, 4, 6, 8, 12, 16, 20):
                    m2, m6, msd = single(lam, nb, rho, sd_v)
                    loss = (m2 - t2) ** 2 + (m6 - t6) ** 2 + ((msd - tsd) / tsd) ** 2 / 4
                    if best is None or loss < best[0]:
                        best = (loss, nb, rho)
            cal[k] = best; tot += best[0]
        if best_all is None or tot < best_all[0]:
            best_all = (tot, sd_v, cal)
    _, sd_v, cal = best_all
    for lab, every in (("", None), ("Det", {0: 2})):
        mids = []
        for _ in range(400):
            P, _, _ = MC.simulate([tg[k][0] for k in SYS], [cal[k][1] for k in SYS], sd_v, 92, grid=GRID, rhos=[cal[k][2] for k in SYS], every=every)
            r = D.vecm_shares(P, lags=1)
            if r is not None:
                mids.append(r["mid"])
        mids = np.array(mids)
        for j, k in enumerate(SYS):
            tag = "".join(p_.capitalize() for p_ in k.split("_"))
            d = [mids[rng.integers(0, len(mids), n), j].mean() for _ in range(2000)]
            M[f"ph{tag}Null{lab}"] = f(mids[:, j].mean()); M[f"ph{tag}Null{lab}Lo"] = f(np.percentile(d, 2.5)); M[f"ph{tag}Null{lab}Hi"] = f(np.percentile(d, 97.5))
    for k in SYS:
        tag = "".join(p_.capitalize() for p_ in k.split("_"))
        M[f"ph{tag}CalNoise"] = f(cal[k][1], 1); M[f"ph{tag}CalRho"] = f(cal[k][2], 2)
    # downsampling check: the five fifteen-minute weekends with the perpetual reduced to its hourly closes
    rows2 = []
    for tk, ser in series.items():
        if "hl_perp" not in ser:
            continue
        s15 = ser["hl_perp"]
        hourly = s15[s15.index.minute == 0]
        cl = S.closures(S.stock_daily(tk))
        cl = cl[(cl.t_close >= s15.index[0]) & ((cl.open_day - cl.close_day).dt.days == 3)]
        for _, c in cl.iterrows():
            t0, t1 = D.segment_bounds(c, "dark")
            for lab, pp in (("Fifteen", s15), ("Hourly", hourly)):
                sub = {k: (pp if k == "hl_perp" else ser[k]) for k in SYS if k in ser}
                P, _ = D.on_grid(sub, t0, t1, GRID)
                if all(k in P.columns for k in SYS):
                    r = D.vecm_shares(P[SYS], lags=1)
                    if r is not None:
                        rows2.append(dict(lab=lab, weekend=c.close_day, mid=r["mid"][0]))
    R2 = pd.DataFrame(rows2)
    for lab in ("Fifteen", "Hourly"):
        z = R2[R2.lab == lab]
        M[f"phDown{lab}"] = f(z.groupby("weekend").mid.mean().mean()); M[f"phDown{lab}N"] = f"{len(z)}"
    print({k: v for k, v in M.items()})
    (S.RES / "ph_numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")


if __name__ == "__main__":
    main()
