#!/usr/bin/env python3
"""
Order in which code/fetch_solana.py fetches Ondo's Solana trades (the free archive RPC serves about one
transaction a second): (1) every trade in the weekend window (Friday 15:00 to Monday 10:30 New York) after
12 June 2026, (2) the same window before, (3) a 10% random sample (seed 1) of the remaining trades; each
tier is shuffled, so the trades fetched so far are a uniform sample of it.
Output: data/onchain/solana/ondovault_order.txt and ondovault_tiers.txt (tier sizes)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "onchain" / "solana"
RATE_OPEN, SEED = 0.10, 1


def main():
    d = pd.DataFrame([json.loads(l) for l in open(D / "ondovault_sigs.jsonl")])
    d = d[d.err.isna()].drop_duplicates("signature").sort_values("blockTime").reset_index(drop=True)
    t = pd.to_datetime(d.blockTime, unit="s", utc=True)
    ny = t.dt.tz_convert("America/New_York")
    h, dw = ny.dt.hour + ny.dt.minute / 60, ny.dt.dayofweek
    closed = (dw >= 5) | ((dw == 4) & (h >= 15)) | ((dw == 0) & (h < 10.5))
    post = t > pd.Timestamp("2026-06-12", tz="UTC")
    u = np.random.default_rng(SEED).random(len(d))
    tiers = [d[closed & post], d[closed & ~post], d[~closed & (u < RATE_OPEN)]]
    tiers = [x.sample(frac=1, random_state=SEED) for x in tiers]   # a partial fetch is a uniform sample of each tier
    (D / "ondovault_order.txt").write_text("\n".join(pd.concat(tiers).signature))
    (D / "ondovault_tiers.txt").write_text(" ".join(str(len(x)) for x in tiers))
    print([len(x) for x in tiers])


if __name__ == "__main__":
    main()
