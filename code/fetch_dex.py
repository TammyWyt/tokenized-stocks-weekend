#!/usr/bin/env python3
"""
Hourly prices of tokenized stocks in decentralized-exchange pools on every chain GeckoTerminal indexes
(public API, no key, 30 calls per minute, last 180 days).

For each underlying T we search pools for T+"x" (Backed xStocks) and T+"on" (Ondo Global Markets), keep
pools in which that token is one side, whose symbol matches exactly and whose reserve is at least $5,000,
and download hourly USD candles of the stock token in each pool.

Output: data/dex/pools.csv (network, dex, pool, token, symbol, family, ticker, reserve_usd, created) and
data/dex/<network>/<pool>.csv with columns t (bar end, UTC seconds), close, qv (USD volume).
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "dex"
API = "https://api.geckoterminal.com/api/v2"
GAP = 2.2   # seconds between calls
S = requests.Session()
S.headers["accept"] = "application/json"
_last = [0.0]


def get(path, **params):
    for i in range(8):
        w = _last[0] + GAP - time.time()
        if w > 0:
            time.sleep(w)
        _last[0] = time.time()
        try:
            r = S.get(API + path, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(20 * (i + 1))
                continue
            if r.status_code in (401, 404):
                return None
            return r.json()
        except Exception:  # noqa: BLE001
            time.sleep(5)
    return None


def tickers():
    v = ROOT / "data" / "venues"
    tk = set()
    for d in ("bybit_x", "gate_x", "mexc_x", "gate_on", "hl_perp"):
        tk |= {p.stem for p in (v / d).glob("*.csv")}
    tk |= {p.name[:-8] for p in (ROOT / "data" / "kraken").glob("*USD.csv")}
    return sorted(tk)


def discover():
    rows = []
    for t in tickers():
        for fam, suf in (("xStocks", "x"), ("Ondo", "on")):
            sym = (t + suf).lower()
            for page in (1, 2):
                d = get("/search/pools", query=t + suf, page=page, include="base_token,quote_token")
                if not d or not d.get("data"):
                    break
                tok = {x["id"]: x["attributes"] for x in d.get("included", [])}
                for p in d["data"]:
                    a, r = p["attributes"], p["relationships"]
                    net = p["id"].split("_", 1)[0]
                    for side in ("base_token", "quote_token"):
                        tid = r[side]["data"]["id"]
                        ta = tok.get(tid, {})
                        if (ta.get("symbol") or "").lower() == sym and float(a.get("reserve_in_usd") or 0) >= 5000:
                            rows.append(dict(network=net, dex=r["dex"]["data"]["id"], pool=a["address"],
                                             token=ta.get("address"), symbol=ta.get("symbol"), family=fam, ticker=t,
                                             reserve_usd=float(a["reserve_in_usd"]), created=a["pool_created_at"]))
                if len(d["data"]) < 20:
                    break
        print(t, len(rows), flush=True)
    P = pd.DataFrame(rows).drop_duplicates(["network", "pool", "token"])
    OUT.mkdir(parents=True, exist_ok=True)
    P.to_csv(OUT / "pools.csv", index=False)
    return P


def candles(net, pool, token, pages=3):   # 3,000 hours: back to June 2026, every post-switch weekend
    rows, before = [], int(time.time())
    for _ in range(pages):
        d = get(f"/networks/{net}/pools/{pool}/ohlcv/hour", aggregate=1, limit=1000, before_timestamp=before,
                currency="usd", token=token)
        l = ((d or {}).get("data") or {}).get("attributes", {}).get("ohlcv_list") or []
        if not l:
            break
        rows += [(int(x[0]) + 3600, float(x[4]), float(x[5])) for x in l]
        before = int(l[-1][0])
        if len(l) < 1000:
            break
    return rows


def main():
    P = pd.read_csv(OUT / "pools.csv") if (OUT / "pools.csv").exists() and "fresh" not in sys.argv else discover()
    print(len(P), "pools", P.groupby(["network", "family"]).size().to_dict(), flush=True)
    for _, r in P.sort_values("reserve_usd", ascending=False).iterrows():
        f = OUT / r.network / f"{r.pool}.csv"
        if f.exists():
            continue
        rows = candles(r.network, r.pool, r.token)
        f.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=["t", "close", "qv"]).drop_duplicates("t").sort_values("t").to_csv(f, index=False)
        print(r.network, r.symbol, r.pool[:10], len(rows), flush=True)


if __name__ == "__main__":
    main()
