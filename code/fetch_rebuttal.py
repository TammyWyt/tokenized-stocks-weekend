#!/usr/bin/env python3
"""
Data for the additional checks (code/rebuttal_checks.py), kept apart from the paper's inputs.

  usdt     USDT-USD five-minute closes, Coinbase, 1 February to 17 October 2026
  btc      BTCUSDT five-minute closes, Bybit spot, same period
  new      the weekends after the paper's sample (17 October to 14 December 2026): five-minute bars of Bybit and
           MEXC, every Kraken trade, and daily and hourly prices of the twelve stocks and the two index futures

Public endpoints without keys, read only. Output: data/rebuttal/.
Usage: python3 fetch_rebuttal.py usdt|btc|new
"""
import concurrent.futures as cf
import sys
import time
from pathlib import Path

import pandas as pd
import requests

import fetch_fine as F
import fetch_kraken_trades as K
import fetch_stock_prices as Y
import fetch_venues as V

OUT = V.ROOT / "data" / "rebuttal"
T0, T1 = int(pd.Timestamp("2026-02-01", tz="UTC").timestamp()), int(pd.Timestamp("2026-10-17", tz="UTC").timestamp())
N0, N1 = int(pd.Timestamp("2026-10-16", tz="UTC").timestamp()), int(pd.Timestamp("2026-12-15", tz="UTC").timestamp())
M = 300


def coinbase(a):
    for i in range(6):
        r = requests.get("https://api.exchange.coinbase.com/products/USDT-USD/candles", timeout=30,
                         params={"granularity": M, "start": pd.Timestamp(a, unit="s").isoformat(), "end": pd.Timestamp(a + 299 * M, unit="s").isoformat()})
        if r.status_code == 200:
            return [(int(x[0]) + M, float(x[4]), float(x[5])) for x in r.json()]
        time.sleep(2 ** i)
    raise RuntimeError(a)


def save(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(rows, columns=["t", "close", "qv"]).drop_duplicates("t").sort_values("t")
    d.to_csv(path, index=False)
    g = d.t.diff().dropna()
    print(path.relative_to(OUT), len(d), "bars, largest gap (min)", g.max() / 60, "gaps over 5 min", int((g > M).sum()), flush=True)


def main():
    what = sys.argv[1]
    if what == "usdt":
        with cf.ThreadPoolExecutor(4) as ex:
            rows = [r for x in ex.map(coinbase, range(T0, T1, 300 * M)) for r in x]
        save(rows, OUT / "usdt_usd.csv")
    elif what == "btc":
        F.START, V.END = T0, T1
        save(F.bybit("BTCUSDT"), OUT / "btc_usdt.csv")
    else:
        F.START, V.END, F.END = N0, N1, N1
        for t in F.TICKERS:
            for venue, sym, fn in (("bybit_x", f"{t}XUSDT", F.bybit), ("mexc_x", f"{t}XUSDT", F.mexc), ("mexc_on", f"{t}ONUSDT", F.mexc)):
                rows = [r for r in fn(sym) if r[0] >= N0]
                if rows:
                    save(rows, OUT / "venues5m" / venue / f"{t}.csv")
        Y.OUT = OUT / "stocks"; Y.OUT.mkdir(parents=True, exist_ok=True)
        for t in F.TICKERS + ["ES=F", "NQ=F"]:
            Y.fetch(t, "1h", "730d"); Y.fetch(t, "1d", "2y")
        K.OUT = OUT / "kraken"; K.OUT.mkdir(parents=True, exist_ok=True)
        for t in F.TICKERS:
            s = K.OUT / f"{t}xUSD.since"
            if not s.exists():
                s.write_text(str(N0 * 10 ** 9))
            K.fetch(f"{t}x")


if __name__ == "__main__":
    main()
