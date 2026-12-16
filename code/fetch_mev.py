#!/usr/bin/env python3
"""
Receipts and block headers of the Ethereum transactions that both trade with Ondo's issuer (TradeExecuted)
and swap an Ondo token in a DEX pool (code/dex_evm.py), for code/mev_analysis.py.

From each receipt: sender, contract called, gas used, effective gas price, position in the block; from each
block: base fee and fee recipient (the builder). Free public RPCs, batched JSON-RPC.

Output: data/dex_evm/mev_receipts.jsonl, data/dex_evm/mev_blocks.jsonl
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "dex_evm"
RPCS = ["https://rpc.mevblocker.io", "https://eth.drpc.org", "https://rpc.flashbots.net",
        "https://eth-mainnet.public.blastapi.io"]
B = 10


def call(i, method, params_list):
    body = [{"jsonrpc": "2.0", "id": k, "method": method, "params": p} for k, p in enumerate(params_list)]
    for attempt in range(8):
        u = RPCS[(i + attempt) % len(RPCS)]
        try:
            r = requests.post(u, json=body, timeout=60).json()
            if isinstance(r, list) and all(x.get("result") for x in r):
                return [x["result"] for x in sorted(r, key=lambda x: x["id"])]
        except Exception:  # noqa: BLE001
            pass
    return None


def run(items, method, mk, out, key, keep=lambda r: r):
    done = set()
    if out.exists():
        done = {json.loads(l)[key] for l in open(out)}
    todo = [x for x in items if x not in done]
    chunks = [todo[i:i + B] for i in range(0, len(todo), B)]
    print(method, len(todo), "to fetch", flush=True)
    with open(out, "a") as f, ThreadPoolExecutor(4) as ex:
        for n, res in enumerate(ex.map(lambda a: call(a[0], method, [mk(x) for x in a[1]]), enumerate(chunks))):
            for r in res or []:
                f.write(json.dumps(keep(r)) + "\n")
            if n % 20 == 0:
                print(method, n, len(chunks), flush=True)


def main():
    g = pd.read_csv(ROOT / "data" / "onchain" / "ondo" / "gm_trades.csv.gz", usecols=["chain", "tx"])
    d = pd.read_csv(D / "dex_trades.csv.gz", usecols=["chain", "tx"])
    txs = sorted(set(g[g.chain == "eth"].tx) & set(d[d.chain == "eth"].tx))

    def slim(r):
        return {k: r.get(k) for k in ("transactionHash", "blockNumber", "transactionIndex", "from", "to",
                                       "gasUsed", "effectiveGasPrice", "status")}
    out = D / "mev_receipts.jsonl"
    run(txs, "eth_getTransactionReceipt", lambda t: [t], out, "transactionHash", slim)
    blocks = sorted({json.loads(l)["blockNumber"] for l in open(out)})
    run(blocks, "eth_getBlockByNumber", lambda b: [b, False], D / "mev_blocks.jsonl", "number",
        lambda b: {**{k: b.get(k) for k in ("number", "baseFeePerGas", "miner", "timestamp")},
                   "ntx": len(b.get("transactions", []))})
    print("done")


if __name__ == "__main__":
    main()
