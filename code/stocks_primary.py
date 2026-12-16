#!/usr/bin/env python3
"""
Parse Ondo Global Markets' primary trades (GMTokenManager TradeExecuted events) into a table, and map
each token to its ticker.

TradeExecuted(executionId, attestationId, chainId, userId, side, asset, price, quantity, expiration,
additionalData), all non-indexed. price is USD per share scaled by 1e18; quantity is tokens scaled by
1e18.

Chains: Ethereum (gm_trades*.jsonl) and BNB Chain (bsc_gm_trades*.jsonl), same event and contract code.
Output: data/onchain/ondo/gm_trades.csv.gz, data/onchain/ondo/tickers.json
"""
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "onchain" / "ondo"


def words(data):
    h = data[2:]
    return [h[i:i + 64] for i in range(0, len(h), 64)]


FILES = {"eth": "gm_trades*.jsonl", "bsc": "bsc_gm_trades*.jsonl"}
CHAINS = os.environ.get("CHAINS", "eth,bsc").split(",")
BSC_RPC = "https://bsc.rpc.blxrbdn.com"


def parse():
    rows, seen = [], set()
    for chain, pat in ((c, FILES[c]) for c in CHAINS):
        for line in (ln for f in sorted(D.glob(pat)) for ln in open(f)):
            x = json.loads(line)
            key = (chain, x["transactionHash"], x["logIndex"])
            if key in seen:
                continue
            seen.add(key)
            w = words(x["data"])
            rows.append({
                "chain": chain, "block": int(x["blockNumber"], 16), "ts": int(x["blockTimestamp"], 16),
                "tx": x["transactionHash"], "log_index": int(x["logIndex"], 16), "execution_id": int(w[0], 16),
                "user_id": "0x" + w[3], "side": int(w[4], 16), "asset": "0x" + w[5][-40:],
                "price": int(w[6], 16) / 1e18, "quantity": int(w[7], 16) / 1e18, "expiration": int(w[8], 16)})
    df = pd.DataFrame(rows).sort_values(["chain", "block", "log_index"])
    df["time"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df["usd"] = df["price"] * df["quantity"]
    return df


def bsc_symbol(a):
    """symbol() of a BNB Chain token by eth_call (ABI-encoded string)."""
    for attempt in range(6):
        try:
            r = requests.post(BSC_RPC, json={"jsonrpc": "2.0", "id": 1, "method": "eth_call",
                                             "params": [{"to": a, "data": "0x95d89b41"}, "latest"]}, timeout=30).json()
            h = r["result"][2:]
            n = int(h[64:128], 16)
            return bytes.fromhex(h[128:128 + 2 * n]).decode()
        except Exception:  # noqa: BLE001
            time.sleep(3 * (attempt + 1))
    return None


def tickers(assets, chain="eth"):
    path = D / "tickers.json"
    m = json.loads(path.read_text()) if path.exists() else {}
    for a in assets:
        if a in m and (m[a] or {}).get("symbol"):
            continue
        if chain == "bsc":
            m[a] = {"symbol": bsc_symbol(a), "name": None}
            path.write_text(json.dumps(m, indent=1))
            continue
        for attempt in range(6):
            try:
                r = requests.get(f"https://eth.blockscout.com/api/v2/tokens/{a}", timeout=30)
                if r.status_code == 200:
                    m[a] = {"symbol": r.json().get("symbol"), "name": r.json().get("name")}
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(10 * (attempt + 1))
        time.sleep(1.2)
        path.write_text(json.dumps(m, indent=1))
    return m


def main():
    df = parse()
    m = tickers(sorted(df.loc[df.chain == "eth", "asset"].str.lower().unique()))
    m = tickers(sorted(df.loc[df.chain == "bsc", "asset"].str.lower().unique()), "bsc")
    df["symbol"] = df["asset"].str.lower().map(lambda a: (m.get(a) or {}).get("symbol"))
    df.to_csv(D / "gm_trades.csv.gz", index=False)
    print(len(df), df["time"].min(), df["time"].max(), df.groupby("chain").size().to_dict())
    print(df.groupby("symbol")["usd"].agg(["count", "sum"]).sort_values("sum", ascending=False).head(30))


if __name__ == "__main__":
    main()
