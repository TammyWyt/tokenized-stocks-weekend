"""Hyperliquid funding history for the HIP-3 equity perpetuals (dex "xyz").

Each hourly record carries the funding rate and the premium, the impact mid relative to the oracle price, so with the
perpetual's own price the oracle can be backed out: oracle = price / (1 + premium). Section 5.1 and Appendix C use it
to say what the perpetual is anchored to while the stock is closed. Writes data/venues15m/hl_funding/<ticker>.csv
(t, fundingRate, premium) over the span of the 15-minute bars (data/venues15m/hl_perp).
"""
import json
import ssl
import time
import urllib.request
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "venues15m" / "hl_funding"
URL = "https://api.hyperliquid.xyz/info"


def post(body):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
        return json.load(r)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for p in sorted((DATA / "venues15m" / "hl_perp").glob("*.csv")):
        tk = p.stem
        bars = pd.read_csv(p)
        t0, t1 = int(bars.t.min()) * 1000, int(bars.t.max()) * 1000 + 3600_000
        rows, t = [], t0
        while t < t1:
            d = post({"type": "fundingHistory", "coin": f"xyz:{tk}", "startTime": t, "endTime": t1})
            if not isinstance(d, list) or not d:
                break
            rows += [(int(r["time"]) // 1000, float(r["fundingRate"]), float(r["premium"])) for r in d]
            nt = int(d[-1]["time"]) + 1
            if nt <= t:
                break
            t = nt
            time.sleep(0.2)
        df = pd.DataFrame(rows, columns=["t", "fundingRate", "premium"]).drop_duplicates("t")
        df.to_csv(OUT / f"{tk}.csv", index=False)
        print(tk, len(df))


if __name__ == "__main__":
    main()
