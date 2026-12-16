#!/usr/bin/env python3
"""
Hourly prices (regular, pre- and post-market) of the US stocks and ETFs underlying the tokenized stocks,
from Yahoo Finance's public chart endpoint (no key), over the last 730 days, plus daily bars.

Output: data/stocks/<TICKER>_1h.json and <TICKER>_1d.json (raw chart responses).
Usage: python3 code/fetch_stock_prices.py TICKER [TICKER ...]
"""
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "stocks"
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{t}"
HEAD = {"User-Agent": "Mozilla/5.0"}


def fetch(t, interval, rng):
    path = OUT / f"{t}_{interval}.json"
    if path.exists():
        return
    for attempt in range(6):
        try:
            r = requests.get(URL.format(t=t), headers=HEAD, timeout=60,
                             params={"interval": interval, "range": rng, "includePrePost": "true"})
            if r.status_code == 200 and r.json()["chart"]["result"]:
                path.write_text(r.text)
                return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5 * 2 ** attempt)
    print("FAILED", t, interval, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for t in sys.argv[1:]:
        fetch(t, "1h", "730d")
        fetch(t, "1d", "2y")
        time.sleep(1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
