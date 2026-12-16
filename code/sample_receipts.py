#!/usr/bin/env python3
"""
Draw the sample of Ondo secondary-trade transactions whose receipts are fetched (code/fetch_receipts.py).

Candidates: transactions that move one of the twelve Ondo tokens between two addresses neither of which is
the zero address or the GMTokenManager. Each is kept with probability 0.30 if it falls in the weekend
closure (Friday 16:00 to Monday 09:30 New York) and 0.03 otherwise, using numpy's default_rng(1) over the
sorted hashes. code/stocks_analysis.py weights priced trades by the inverse of these rates.

Output: data/onchain/ondo/on_hashes_<k>.txt, k = 0..5 (six fetch workers).
"""
import collections
import glob
import json

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

Z = "0x" + "0" * 40
GM = "0x2c158bc456e027b2affccadf1bdbd9f5fc4c5c8c"
RATE_CLOSED, RATE_OPEN, SEED = 0.30, 0.03, 1


def main():
    tx, ts = collections.defaultdict(list), {}
    for f in sorted(glob.glob(str(ROOT / "data/onchain/ondo/on_transfers*.jsonl"))):
        for line in open(f):
            x = json.loads(line)
            a, b = "0x" + x["topics"][1][-40:], "0x" + x["topics"][2][-40:]
            tx[x["transactionHash"]].append((a, b))
            ts[x["transactionHash"]] = int(x["blockTimestamp"], 16)
    cand = sorted(h for h, v in tx.items() if any(Z not in p and GM not in p for p in v))
    t = pd.to_datetime(pd.Series([ts[h] for h in cand]), unit="s", utc=True).dt.tz_convert("America/New_York")
    hour = (t.dt.hour + t.dt.minute / 60).values
    dow = t.dt.dayofweek.values
    closed = (dow >= 5) | ((dow == 4) & (hour >= 16)) | ((dow == 0) & (hour < 9.5))
    u = np.random.default_rng(SEED).random(len(cand))
    keep = [h for h, c, r in zip(cand, closed, u) if (c and r < RATE_CLOSED) or ((not c) and r < RATE_OPEN)]
    for k in range(6):
        open(ROOT / f"data/onchain/ondo/on_hashes_{k}.txt", "w").write("\n".join(keep[k::6]))
    print(len(cand), len(keep))


if __name__ == "__main__":
    main()
