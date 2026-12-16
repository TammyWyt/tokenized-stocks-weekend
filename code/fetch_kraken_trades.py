#!/usr/bin/env python3
"""
Every trade in Kraken's xStocks/USD order books (public Trades endpoint, no key), from the first trade
to now. xStocks trade on Kraken at all hours, while Backed mints and redeems them only in exchange hours,
so on weekends the book has no primary anchor.

Output: data/kraken/<PAIR>.csv (time, price, volume, side, ordertype). Resumable.
Usage: python3 code/fetch_kraken_trades.py SPYx NVDAx ...
"""
import csv
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "kraken"
URL = "https://api.kraken.com/0/public/Trades"


def fetch(base):
    pair = f"{base}USD"
    path, state = OUT / f"{pair}.csv", OUT / f"{pair}.since"
    since = state.read_text().strip() if state.exists() else "0"
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        while True:
            for attempt in range(10):
                try:
                    j = requests.get(URL, params={"pair": pair, "asset_class": "tokenized_asset", "since": since},
                                     timeout=60).json()
                    if not j.get("error"):
                        break
                    if any("Unknown asset pair" in e for e in j["error"]):
                        print("UNKNOWN", pair, flush=True)
                        return
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(min(5 * 2 ** attempt, 120))
            else:
                raise RuntimeError(pair)
            r = j["result"]
            trades = next(v for k, v in r.items() if k != "last")
            for t in trades:
                w.writerow([f"{t[2]:.6f}", t[0], t[1], t[3], t[4]])
            f.flush()
            if r["last"] == since or not trades:
                break
            since = r["last"]
            state.write_text(since)
            if len(trades) < 1000:
                break
            time.sleep(1.1)
    print("done", pair, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for base in sys.argv[1:]:
        fetch(base)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
