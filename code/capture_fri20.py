"""Capture re-based at Friday 20:00.

The capture curves of stocks_analysis.py measure every move from the hour before Friday's 16:00 close, so
they contain what the Friday post-market revealed. Here each price's move is measured from the same source's
median price in the two hours before Friday 20:00 New York (BASE_WIDTH), and the gap is the stock's Monday open against its last
hourly post-market bar up to 20:00; capture is the slope of the move on that gap across token-weekends, with a
bootstrap over weekends, for the issuer's quote and Kraken on single stocks after the switch, on the
token-weekends both price. Writes results/capb_numbers.tex (macros capB{Iss,Kr}Stock{Hour}).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import stocks_analysis as S  # noqa: E402
import discovery_analysis as D  # noqa: E402

CL = {"COIN", "MSTR", "CRCL"}   # crypto-linked stocks, whose main driver trades through the weekend

HOURS = [("Sat", 12, "SatTwelve"), ("Sun", 12, "SunTwelve"), ("Sun", 17, "SunSeventeen"), ("Sun", 20, "SunTwenty"),
         ("Mon", 3, "MonThree"), ("Mon", 9, "MonNine")]
M = {}
BASE_WIDTH = "2h"   # the base is the median price in the two hours before Friday 20:00


def panel(series, width, min_base=1, how="median"):
    rows = []
    for tk, x in series.items():
        if not (S.DATA / "stocks" / f"{tk}_1d.json").exists() or x.empty:
            continue
        try:
            sh = S.stock_hourly(tk)["close"]
        except Exception:  # noqa: BLE001
            continue
        cl = S.closures(S.stock_daily(tk))
        span = (cl.open_day - cl.close_day).dt.days
        cl = cl[(cl.t_close > x.index[0]) & (cl.t_open < x.index[-1]) & (span == 3)]
        for _, c in cl.iterrows():
            tb = c.t_close + pd.Timedelta("4h")                      # Friday 20:00 New York, the post-market close
            sh_ = sh[(sh.index > c.t_close) & (sh.index <= tb)]      # the stock's last post-market bar
            if sh_.empty:
                continue
            base = S.window(x, tb, BASE_WIDTH)
            if len(base) < min_base:
                continue
            B = S.agg_price(base, how)
            o0 = pd.Timestamp(c.open_day.year, c.open_day.month, c.open_day.day, tz=S.NY)
            r = {"ticker": tk, "kind": S.kind(tk), "close_day": c.close_day, "post": S.is_post(c.t_close),
                 "g": np.log(c.p_open / sh_.iloc[-1])}
            for d, h, mac in HOURS:
                ts = (o0 + pd.Timedelta(days=S.DAY[d], hours=h)).tz_convert("UTC")
                w = S.window(x, ts, width)
                r[mac] = np.log(S.agg_price(w, how) / B) if len(w) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    df = S.primary()
    df = S.add_mid(df, S.half_spreads(df, "1min"))
    post = df[df.time > S.SWITCH]
    krs = S.kraken()
    Q = panel(S.series_from(post[post.ticker.isin(set(krs))], "mid"), "2h")
    K = panel({tk: x[["price"]] for tk, x in krs.items()}, "2h", 1)
    K = K[K.post]
    Qs, Ks = Q[Q.kind == "stock"], K[K.kind == "stock"]
    keys = set(zip(Qs.ticker, Qs.close_day)) & set(zip(Ks.ticker, Ks.close_day))
    Qm = Qs[[k in keys for k in zip(Qs.ticker, Qs.close_day)]]
    Km = Ks[[k in keys for k in zip(Ks.ticker, Ks.close_day)]]
    # the leading books, on their own post-switch single-stock token-weekends (Bybit does not list the ETFs)
    ser = D.load_series(df.iloc[0:0].assign(mid=np.nan), krs, pd.DataFrame(columns=["ticker", "time", "mid"]))
    books = {}
    for venue, name in (("bybit_x", "By"), ("mexc_on", "Mx")):
        B = panel({tk: pd.DataFrame({"price": d[venue]}) for tk, d in ser.items() if venue in d}, "2h", 1)
        books[name] = B[B.post & (B.kind == "stock")]
    def write(name, P, suffix="Stock"):
        for _, _, mac in HOURS:
            c = S.capture(P, mac, n_boot=1000)
            key = f"capB{name}{suffix}{mac}"
            M[key] = S.fmt(c["k"]); M[key + "Lo"] = S.fmt(c["lo"]); M[key + "Hi"] = S.fmt(c["hi"])
            M[key + "N"] = f"{c['n']}"; M[key + "NW"] = f"{c['n_w']}"
    for name, P in (("Iss", Qm), ("Kr", Km), ("By", books["By"]), ("Mx", books["Mx"])):
        write(name, P)
        # the crypto-linked three against the other nine
        write(name, P[P.ticker.isin(CL)], "Three"); write(name, P[~P.ticker.isin(CL)], "Nine")
    # a pooled estimate: the median of the available venues' moves (issuer, Kraken, Bybit, MEXC) per token-weekend and hour
    frames = {"Iss": Qm, "Kr": Km, "By": books["By"], "Mx": books["Mx"]}
    cols = [m for _, _, m in HOURS]
    allk = pd.concat([P[["ticker", "close_day", "g"] + cols].assign(src=n) for n, P in frames.items()])
    med = allk.groupby(["ticker", "close_day"]).agg({**{c: "median" for c in cols}, "g": "first", "src": "size"}).reset_index()
    med = med[med.src >= 2]
    write("Med", med); write("Med", med[med.ticker.isin(CL)], "Three"); write("Med", med[~med.ticker.isin(CL)], "Nine")
    M["capBMedNVenues"] = f"{med.src.mean():.1f}"
    # placebo: the same moves against the following weekend's gap of the same token, which no weekend price can know
    pl = med.sort_values(["ticker", "close_day"]).copy()
    pl["g"] = pl.groupby("ticker").g.shift(-1)
    pl = pl.dropna(subset=["g"])
    write("Plac", pl[~pl.ticker.isin(CL)], "Nine")
    M["capBNWeekends"] = f"{Qm.close_day.nunique()}"
    M["capBByNWeekends"] = f"{books['By'].close_day.nunique()}"
    print(pd.DataFrame({k: v for k, v in M.items()}, index=[0]).T.to_string())
    (S.RES / "capb_numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(M.items())))


if __name__ == "__main__":
    main()
