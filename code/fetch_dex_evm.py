#!/usr/bin/env python3
"""
Swap events of every decentralized-exchange pool in data/dex_evm/pools.csv (code/dex_pools_evm.py), from
public RPCs without keys, in parallel block windows (resumable: finished windows are listed in
data/dex_evm/<chain>_done.txt).

Event signatures:
  Uniswap/PancakeSwap v2  Swap(sender, amount0In, amount1In, amount0Out, amount1Out, to)
  Uniswap v3              Swap(sender, recipient, int256 amount0, int256 amount1, sqrtPriceX96, liquidity, tick)
  PancakeSwap v3          same plus protocol fees
  Uniswap v4              PoolManager Swap(bytes32 id, sender, int128 amount0, int128 amount1, ...)

Output: data/dex_evm/<chain>_swaps.jsonl (raw logs). We run it for Ethereum; the free BNB Chain node takes
6-30 seconds per filtered 5,000-block query, too slow for 60 million blocks, and BNB Chain DEX liquidity in
Ondo tokens is small, so BNB Chain pools enter through GeckoTerminal's hourly bars (code/fetch_dex.py).
Usage: python3 code/fetch_dex_evm.py CHAIN [WORKERS]
"""
import concurrent.futures as cf
import json
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "dex_evm"
RPC = {"eth": [("https://rpc.mevblocker.io", 20_000)],
       "bsc": [("https://bsc.rpc.blxrbdn.com", 5_000)]}   # drpc free tier rejects these ranges
TOPIC = {"uni_v2": "0xd78ad95fa46c994b6551d0da85fc275fe613ce37657fb8d5e3d130840159d822",
         "cake_v2": "0xd78ad95fa46c994b6551d0da85fc275fe613ce37657fb8d5e3d130840159d822",
         "uni_v3": "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67",
         "cake_v3": "0x19b47279256b2a23a1665c810c8d55a1758940ee09377d4f8d26497a3577dc83",
         "uni_v4": "0x40e9cecb9f5f1f1c5b9c97dec2917b7ee92e57ba5563708daca94dd84ad7112f"}
POOL_MANAGER = {"eth": "0x000000000004444c5dc75cB358380D2e3dE08A90"}
START = {"eth": 22_900_000, "bsc": 68_500_000}
lock = threading.Lock()


def rpc(chain, method, params, k):
    for i in range(10):
        u = RPC[chain][(k + i) % len(RPC[chain])][0]
        try:
            j = requests.post(u, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, timeout=90).json()
            if "result" in j:
                return j["result"]
            if "limit" in str(j.get("error")).lower() or "range" in str(j.get("error")).lower():
                return "SPLIT"
        except Exception:  # noqa: BLE001
            pass
        time.sleep(min(2 ** i, 30))
    return None


def filters(chain, P):
    f = []
    for kind, g in P.groupby("kind"):
        if kind == "uni_v4":
            ids = list(g.pool)
            for i in range(0, len(ids), 100):
                f.append({"address": POOL_MANAGER[chain], "topics": [TOPIC[kind], ids[i:i + 100]]})
        else:
            a = list(g.pool)
            for i in range(0, len(a), 200):
                f.append({"address": a[i:i + 200], "topics": [TOPIC[kind]]})
    return f


def fetch(chain, flt, a, b, k):
    r = rpc(chain, "eth_getLogs", [{**flt, "fromBlock": hex(a), "toBlock": hex(b)}], k)
    if r == "SPLIT" and b > a:
        m = (a + b) // 2
        return fetch(chain, flt, a, m, k) + fetch(chain, flt, m + 1, b, k)
    if r is None or r == "SPLIT":
        raise RuntimeError(f"{chain} {a}-{b}")
    return r


def main():
    chain = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    P = pd.read_csv(OUT / "pools.csv")
    P = P[P.chain == chain]
    F = filters(chain, P)
    span = min(s for _, s in RPC[chain])
    head = int(rpc(chain, "eth_blockNumber", [], 0), 16) - 20
    done_f = OUT / f"{chain}_done.txt"
    done = set(done_f.read_text().split()) if done_f.exists() else set()
    jobs = [(i, a, min(a + span - 1, head)) for a in range(START[chain], head + 1, span) for i in range(len(F))]
    jobs = [j for j in jobs if f"{j[0]}:{j[1]}" not in done]
    print(len(F), "filters", len(jobs), "windows to fetch", flush=True)

    def one(ix):
        n, (i, a, b) = ix
        try:
            return i, a, fetch(chain, F[i], a, b, n)
        except RuntimeError:
            return i, a, None

    n = 0
    with open(OUT / f"{chain}_swaps.jsonl", "a") as fh, open(done_f, "a") as dh, cf.ThreadPoolExecutor(workers) as ex:
        for i, a, logs in ex.map(one, enumerate(jobs)):
            if logs is None:
                continue
            for x in logs:
                fh.write(json.dumps({k: x.get(k) for k in ("address", "topics", "data", "blockNumber",
                                                           "blockTimestamp", "transactionHash", "logIndex")}) + "\n")
            dh.write(f"{i}:{a}\n")
            n += 1
            if n % 500 == 0:
                fh.flush()
                dh.flush()
                print(n, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
