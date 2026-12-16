#!/usr/bin/env python3
"""
Secondary-trade prices of tokenized stocks from transaction receipts (code/fetch_receipts.py).

For each transaction and tokenized stock T, every address's net change in T and in cash (USDC, USDT,
USDon, DAI, USDS, PYUSD at $1; WETH at the hourly ETH-USD price) is computed. An address whose T balance
and cash balance move in opposite directions traded T; its price is |cash| / |T|. Addresses whose T
balance nets to zero (routers) or that touch the zero address (mints and burns) are not trades. A
transaction's price is the median over its trading addresses, which differ only by fees; its size is the
largest |T| among them. Trades in which the issuer mints or redeems in the same transaction are flagged.

Output: data/onchain/ondo/secondary_<name>.csv.gz
Usage: python3 code/stocks_secondary.py NAME TOKENS_JSON   (TOKENS_JSON maps token address -> ticker)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "onchain" / "ondo"
Z = "0x" + "0" * 40
GM = "0x2c158bc456e027b2affccadf1bdbd9f5fc4c5c8c"
USD = {"0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": 6, "0xdac17f958d2ee523a2206206994597c13d831ec7": 6,
       "0xace8e719899f6e91831b18ae746c9a965c2119f1": 18, "0x6b175474e89094c44da98b954eedeac495271d0f": 18,
       "0xdc035d45d973e3ec169d2276ddab16f1e407384f": 18, "0x6c3ea9036406852006290770bedfcaba0e23a0e8": 6}
WETH = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"


def eth_usd():
    j = json.loads((ROOT / "data" / "stocks" / "ETH-USD_1h.json").read_text())["chart"]["result"][0]
    # bars indexed at their end, so that .asof(t) never uses a price formed after t
    s = pd.Series(j["indicators"]["quote"][0]["close"],
                  index=pd.to_datetime(j["timestamp"], unit="s", utc=True) + pd.Timedelta("1h")).dropna()
    return s


def main():
    name, tokens = sys.argv[1], {k.lower(): v for k, v in json.loads(Path(sys.argv[2]).read_text()).items()}
    ts = {}
    for f in D.glob(f"{name}_transfers*.jsonl"):
        for line in open(f):
            x = json.loads(line)
            ts[x["transactionHash"]] = int(x["blockTimestamp"], 16)
    eth = eth_usd()
    rows = []
    seen = set()
    for line in (ln for f in sorted(D.glob(f"receipts_{name}*.jsonl")) for ln in open(f)):
        r = json.loads(line)
        if r["tx"] in seen:
            continue
        seen.add(r["tx"])
        tr = r["transfers"]
        t = pd.Timestamp(ts.get(r["tx"], 0), unit="s", tz="UTC")
        primary = any(Z in (a, b) and tok in tokens for tok, a, b, _ in tr) or any(GM in (a, b) for _, a, b, _ in tr)
        px_eth = eth.asof(t) if len(eth) and t >= eth.index[0] else np.nan
        weth = any(k == WETH for k, _, _, _ in tr)
        for tok in {x[0] for x in tr if x[0] in tokens}:
            dt, dc = defaultdict(float), defaultdict(float)
            for k, a, b, amt in tr:
                if k == tok:
                    v = amt / 1e18
                elif k in USD:
                    v = amt / 10 ** USD[k]
                elif k == WETH and px_eth == px_eth:
                    v = amt / 1e18 * px_eth
                else:
                    continue
                book = dt if k == tok else dc
                book[a] -= v
                book[b] += v
            cand = [(abs(dc[a]) / abs(q), abs(q)) for a, q in dt.items()
                    if a != Z and abs(q) > 1e-9 and abs(dc.get(a, 0)) > 1e-6 and np.sign(dc[a]) == -np.sign(q)]
            if not cand:
                continue
            buyer_side = max(((np.sign(q), abs(q)) for a, q in dt.items() if a != Z and abs(dc.get(a, 0)) > 1e-6
                              and np.sign(dc[a]) == -np.sign(q)), key=lambda z: z[1])[0]
            rows.append({"tx": r["tx"], "time": t, "ticker": tokens[tok], "price": float(np.median([c[0] for c in cand])),
                         "qty": max(c[1] for c in cand), "n_parties": len(cand), "primary_in_tx": primary,
                         "sender": r["from"], "target": r["to"], "side_largest": buyer_side, "weth_in_tx": weth})
    df = pd.DataFrame(rows)
    df["usd"] = df["price"] * df["qty"]
    df.to_csv(D / f"secondary_{name}.csv.gz", index=False)
    print(len(df), df["ticker"].value_counts().head(12).to_dict())


if __name__ == "__main__":
    main()
