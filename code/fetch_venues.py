#!/usr/bin/env python3
"""
Hourly candles of tokenized and perpetual stock markets that trade 24/7, from public endpoints without keys.

Venues and instruments (T = underlying ticker with Yahoo data in data/stocks):
  bybit_x   Bybit spot, Backed xStocks           {T}XUSDT
  gate_x    Gate spot, Backed xStocks            {T}X_USDT
  mexc_x    MEXC spot, Backed xStocks            {T}XUSDT
  gate_on   Gate spot, Ondo Global Markets       {T}ON_USDT
  mexc_on   MEXC spot, Ondo Global Markets       {T}ONUSDT
  hl_perp   Hyperliquid HIP-3 perpetuals (xyz)   xyz:{T}

Symbols that collide with crypto tokens (GMX for GM, RON for R, ...) are dropped by
code/venue_analysis.py, which keeps a market only if its median price is within a factor of 1.5 of the
underlying's daily close.

Output: data/venues/<venue>/<T>.csv with columns t (bar end, UTC seconds), close, qv (quote volume, USD).
"""
import concurrent.futures as cf
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "venues"
START = int(pd.Timestamp("2025-06-01", tz="UTC").timestamp())
END = int(pd.Timestamp("2026-10-17", tz="UTC").timestamp())
H = 3600
S = requests.Session()


def get(url, **kw):
    for i in range(6):
        try:
            r = S.get(url, timeout=30, **kw)
            if r.status_code == 429:
                time.sleep(2 ** i)
                continue
            return r.json()
        except Exception:  # noqa: BLE001
            time.sleep(2 ** i)
    return None


def post(url, body):
    for i in range(6):
        try:
            r = S.post(url, json=body, timeout=30)
            if r.status_code == 429:
                time.sleep(2 ** i)
                continue
            return r.json()
        except Exception:  # noqa: BLE001
            time.sleep(2 ** i)
    return None


# ---------------------------------------------------------------- symbol lists
def listings():
    by = get("https://api.bybit.com/v5/market/instruments-info", params={"category": "spot", "limit": 1000})
    gt = get("https://api.gateio.ws/api/v4/spot/currency_pairs")
    mx = get("https://api.mexc.com/api/v3/exchangeInfo")
    hl = post("https://api.hyperliquid.xyz/info", {"type": "meta", "dex": "xyz"})
    return {"bybit": {x["symbol"] for x in by["result"]["list"]},
            "gate": {x["id"] for x in gt},
            "mexc": {x["symbol"] for x in mx["symbols"]},
            "hl": {x["name"] for x in hl["universe"]}}


def markets(tickers):
    L = listings()
    m = []
    for t in tickers:
        for venue, sym, ok in (("bybit_x", f"{t}XUSDT", "bybit"), ("gate_x", f"{t}X_USDT", "gate"),
                               ("mexc_x", f"{t}XUSDT", "mexc"), ("gate_on", f"{t}ON_USDT", "gate"),
                               ("mexc_on", f"{t}ONUSDT", "mexc"), ("hl_perp", f"xyz:{t}", "hl")):
            if sym in L[ok]:
                m.append((venue, t, sym))
    return m


# ---------------------------------------------------------------- candles, bar end in seconds
def bybit(sym):
    rows, end = [], END * 1000
    while True:
        d = get("https://api.bybit.com/v5/market/kline",
                params={"category": "spot", "symbol": sym, "interval": "60", "end": end, "limit": 1000})
        x = (d or {}).get("result", {}).get("list", [])
        if not x:
            break
        rows += [(int(r[0]) // 1000 + H, float(r[4]), float(r[6])) for r in x]
        end = int(x[-1][0]) - 1
        if end < START * 1000:
            break
    return rows


def gate(sym):
    rows, lo = [], max(START, int(time.time()) - 9990 * H)
    t = lo
    while t < END:
        d = get("https://api.gateio.ws/api/v4/spot/candlesticks",
                params={"currency_pair": sym, "interval": "1h", "from": t, "to": min(t + 999 * H, END)})
        if isinstance(d, list):
            rows += [(int(r[0]) + H, float(r[2]), float(r[1])) for r in d]
        t += 1000 * H
    return rows


def mexc(sym):
    rows, t = [], START * 1000
    while t < END * 1000:
        d = get("https://api.mexc.com/api/v3/klines",
                params={"symbol": sym, "interval": "60m", "startTime": t, "endTime": min(t + 1000 * H * 1000, END * 1000),
                        "limit": 1000})
        if isinstance(d, list) and d:
            rows += [(int(r[0]) // 1000 + H, float(r[4]), float(r[7])) for r in d]
        t += 1000 * H * 1000
        time.sleep(0.1)
    return rows


def hl(sym):
    d = post("https://api.hyperliquid.xyz/info", {"type": "candleSnapshot", "req": {
        "coin": sym, "interval": "1h", "startTime": START * 1000, "endTime": END * 1000}})
    return [(int(r["T"]) // 1000 + 1, float(r["c"]), float(r["v"]) * float(r["c"])) for r in (d or [])]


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
    tickers = sorted(p.name[:-8] for p in (ROOT / "data" / "stocks").glob("*_1d.json") if "=" not in p.name)
    M = markets(tickers)
    print(len(M), "markets", pd.Series([v for v, _, _ in M]).value_counts().to_dict(), flush=True)
    with cf.ThreadPoolExecutor(8) as ex:
        for v, t, n in ex.map(one, M):
            print(v, t, n, flush=True)


if __name__ == "__main__":
    main()
