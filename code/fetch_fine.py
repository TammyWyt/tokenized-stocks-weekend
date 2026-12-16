#!/usr/bin/env python3
"""
Five-minute candles of tokenized and perpetual stock markets, from the same public endpoints as
code/fetch_venues.py, for the tokens whose weekend price discovery we study.

Output: data/venues5m/<venue>/<T>.csv with columns t (bar end, UTC seconds), close, qv (quote volume, USD).
Gate serves only its last 10,000 bars (about 35 days of 5-minute bars), so gate_* covers the latest weekends.
`fetch_fine.py hl15` writes fifteen-minute bars of the perpetual to data/venues15m/hl_perp (the API serves longer
history at that interval), which discovery_analysis.py reads alongside the five-minute bars.
"""
import concurrent.futures as cf
import sys
import time
from pathlib import Path

import pandas as pd

import fetch_venues as V

OUT = V.ROOT / "data" / "venues5m"
START = int(pd.Timestamp("2026-02-01", tz="UTC").timestamp())
END = V.END
M = 300
TICKERS = ["SPY", "QQQ", "NVDA", "TSLA", "AAPL", "GOOGL", "MSFT", "AMZN", "META", "COIN", "MSTR", "CRCL"]


def bybit(sym):
    rows, end = [], END * 1000
    while True:
        d = V.get("https://api.bybit.com/v5/market/kline",
                  params={"category": "spot", "symbol": sym, "interval": "5", "end": end, "limit": 1000})
        x = (d or {}).get("result", {}).get("list", [])
        if not x:
            break
        rows += [(int(r[0]) // 1000 + M, float(r[4]), float(r[6])) for r in x]
        end = int(x[-1][0]) - 1
        if end < START * 1000:
            break
    return rows


def gate(sym):
    rows, t = [], max(START, int(time.time()) - 9990 * M)
    while t < END:
        d = V.get("https://api.gateio.ws/api/v4/spot/candlesticks",
                  params={"currency_pair": sym, "interval": "5m", "from": t, "to": min(t + 999 * M, END)})
        if isinstance(d, list):
            rows += [(int(r[0]) + M, float(r[2]), float(r[1])) for r in d]
        t += 1000 * M
    return rows


def mexc(sym):
    # MEXC returns at most 500 bars per request whatever the limit, so page from the last bar returned rather than
    # by a fixed step (a fixed step of 1000 bars left a 41.7-hour hole in every 83.3 hours until 25 October 2026)
    rows, t = [], START * 1000
    while t < END * 1000:
        d = V.get("https://api.mexc.com/api/v3/klines",
                  params={"symbol": sym, "interval": "5m", "startTime": t, "endTime": min(t + 1000 * M * 1000, END * 1000),
                          "limit": 1000})
        if isinstance(d, list) and d:
            rows += [(int(r[0]) // 1000 + M, float(r[4]), float(r[7])) for r in d]
            t = int(d[-1][0]) + M * 1000
        else:
            t += 500 * M * 1000
        time.sleep(0.1)
    return rows


def hl(sym):
    rows, t = [], START * 1000
    while t < END * 1000:
        d = V.post("https://api.hyperliquid.xyz/info", {"type": "candleSnapshot", "req": {
            "coin": sym, "interval": "5m", "startTime": t, "endTime": min(t + 4990 * M * 1000, END * 1000)}})
        if not isinstance(d, list) or not d:
            t += 4990 * M * 1000          # nothing listed yet in this window
            continue
        rows += [(int(r["T"]) // 1000 + 1, float(r["c"]), float(r["v"]) * float(r["c"])) for r in d]
        t = int(d[-1]["T"]) + 1
    return rows


def hl15(sym):
    """Fifteen-minute bars of the perpetual: the API serves ten days of five-minute bars but longer history at
    fifteen minutes, which is the grid of the dark-window analysis. Written to data/venues15m/hl_perp."""
    rows, t = [], START * 1000
    while t < END * 1000:
        d = V.post("https://api.hyperliquid.xyz/info", {"type": "candleSnapshot", "req": {
            "coin": sym, "interval": "15m", "startTime": t, "endTime": min(t + 4990 * 3 * M * 1000, END * 1000)}})
        if not isinstance(d, list) or not d:
            t += 4990 * 3 * M * 1000
            continue
        rows += [(int(r["T"]) // 1000 + 1, float(r["c"]), float(r["v"]) * float(r["c"])) for r in d]
        t = int(d[-1]["T"]) + 1
    return rows


FETCH = {"bybit_x": bybit, "gate_x": gate, "mexc_x": mexc, "gate_on": gate, "mexc_on": mexc, "hl_perp": hl}


def one(m):
    venue, t, sym = m
    f = OUT / venue / f"{t}.csv"
    if f.exists():
        return venue, t, -1
    rows = FETCH[venue](sym)
    if rows:
        f.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=["t", "close", "qv"]).drop_duplicates("t").sort_values("t").to_csv(f, index=False)
    return venue, t, len(rows)


def main():
    if sys.argv[1:2] == ["hl15"]:
        # fifteen-minute bars of the perpetual, for the tickers given or the twelve
        for t in sys.argv[2:] or TICKERS:
            f = OUT.parent / "venues15m" / "hl_perp" / f"{t}.csv"
            if f.exists():
                continue
            rows = hl15(f"xyz:{t}")
            if rows:
                f.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows, columns=["t", "close", "qv"]).drop_duplicates("t").sort_values("t").to_csv(f, index=False)
            print("hl_perp 15m", t, len(rows), flush=True)
        return
    tickers = sys.argv[1:] or TICKERS
    ms = V.markets(tickers)
    print(len(ms), "markets", flush=True)
    with cf.ThreadPoolExecutor(4) as ex:
        for venue, t, n in ex.map(one, ms):
            print(venue, t, n, flush=True)


if __name__ == "__main__":
    main()
