#!/usr/bin/env python3
"""
Decentralized-exchange pools of Ondo Global Markets tokens on Ethereum and BNB Chain (public RPCs, no keys).

For every token with primary trades (data/onchain/ondo/gm_trades.csv.gz) and every quote token below, ask
the factories for the pool: Uniswap v2 getPair and Uniswap v3 getPool on Ethereum (fees 0.01, 0.05, 0.3,
1%), PancakeSwap v2/v3 and Uniswap v3 on BNB Chain (fees 0.01, 0.05, 0.25, 1% / 0.01, 0.05, 0.3, 1%).
Uniswap v4 pools have no address; on Ethereum they are found from PoolManager Initialize events whose
currency0 or currency1 is an Ondo token (free BNB Chain RPCs serve at most 5,000-10,000 blocks per query,
too few to scan for them).

Output: data/dex_evm/pools.csv (chain, kind, pool, token, quote, quote_symbol, quote_decimals, token_is_0).
"""
import concurrent.futures as cf
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "dex_evm"
RPC = {"eth": ["https://ethereum-rpc.publicnode.com", "https://eth.drpc.org", "https://rpc.mevblocker.io"],
       "bsc": ["https://bsc.rpc.blxrbdn.com", "https://bsc-dataseed.binance.org", "https://bsc-rpc.publicnode.com"]}
LOG_RPC = {"eth": ["https://rpc.mevblocker.io"]}   # archive logs; drpc free tier rejects these ranges
SPAN = {"eth": 9_999, "bsc": 4_999}
QUOTES = {"eth": {"0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": ("USDC", 6),
                  "0xdac17f958d2ee523a2206206994597c13d831ec7": ("USDT", 6),
                  "0xace8e719899f6e91831b18ae746c9a965c2119f1": ("USDon", 18),
                  "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2": ("WETH", 18),
                  "0x0000000000000000000000000000000000000000": ("ETH", 18)},
          "bsc": {"0x55d398326f99059ff775485246999027b3197955": ("USDT", 18),
                  "0x8ac76a51cc950d9822d68b83fe1ad97b32cd580d": ("USDC", 18),
                  "0x8d0d000ee44948fc98c9b98a4fa4921476f08b0d": ("USD1", 18),
                  "0xbb4cdb9cbd36b01bd1cbaebf2de08d9173bc095c": ("WBNB", 18)}}
FACTORIES = {"eth": [("uni_v2", "0x5C69bEe701ef814a2B6a3EDD4B1652CB9cc5aA6f", None),
                     ("uni_v3", "0x1F98431c8aD98523631AE4a59f267346ea31F984", (100, 500, 3000, 10000))],
             "bsc": [("cake_v2", "0xcA143Ce32Fe78f1f7019d7d551a6402fC5350c73", None),
                     ("cake_v3", "0x0BFbCF9fa4f9C56B0F40a671Ad40E0805A091865", (100, 500, 2500, 10000)),
                     ("uni_v3", "0xdB1d10011AD0Ff90774D0C6Bb92e5C5c8b4461F7", (100, 500, 3000, 10000))]}
POOL_MANAGER = {"eth": "0x000000000004444c5dc75cB358380D2e3dE08A90", "bsc": "0x28e2Ea090877bF75740558f6BFB36A5ffeE9e9dF"}
INITIALIZE = "0xdd466e674ea557f56295e2d0218a125ea4b4f0f6f3307b95f85e6110838d6438"
START = {"eth": 22_900_000, "bsc": 68_500_000}


def rpc(chain, method, params, k=0):
    pool = LOG_RPC.get(chain, RPC[chain]) if method == "eth_getLogs" else RPC[chain]
    for i in range(8):
        u = pool[(k + i) % len(pool)]
        try:
            j = requests.post(u, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, timeout=60).json()
            if "result" in j:
                return j["result"]
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1 + i)
    return None


def word(a):
    return a.lower().replace("0x", "").rjust(64, "0")


def factory_pools(chain, tokens):
    jobs = []
    for kind, fac, fees in FACTORIES[chain]:
        for t in tokens:
            for q in QUOTES[chain]:
                if q == "0x" + "0" * 40:
                    continue
                if fees is None:
                    jobs.append((kind, fac, t, q, "0xe6a43905" + word(t) + word(q)))
                else:
                    for f in fees:
                        jobs.append((kind, fac, t, q, "0x1698ee82" + word(t) + word(q) + hex(f)[2:].rjust(64, "0")))

    def batch(ix):
        k, chunk = ix
        body = [{"jsonrpc": "2.0", "id": n, "method": "eth_call", "params": [{"to": fac, "data": data}, "latest"]}
                for n, (kind, fac, t, q, data) in enumerate(chunk)]
        for i in range(8):
            u = RPC[chain][(k + i) % len(RPC[chain])]
            try:
                r = requests.post(u, json=body, timeout=60).json()
                if isinstance(r, list) and len(r) == len(chunk):
                    got = {x["id"]: x.get("result") for x in r}
                    out = []
                    for n, (kind, fac, t, q, data) in enumerate(chunk):
                        v = got.get(n)
                        if v and len(v) >= 42 and int(v[-40:], 16) != 0:
                            out.append((kind, "0x" + v[-40:], t, q))
                    return out
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1 + i)
        return []

    chunks = [jobs[i:i + 100] for i in range(0, len(jobs), 100)]
    res = []
    with cf.ThreadPoolExecutor(6) as ex:
        for r in ex.map(batch, enumerate(chunks)):
            res += r
    print(chain, "factory", len(jobs), "calls", len(res), "pools", flush=True)
    return res


def v4_pools(chain, tokens):
    head = int(rpc(chain, "eth_blockNumber", []), 16)
    toks = ["0x" + word(t) for t in tokens]
    chunks = [toks[i:i + 100] for i in range(0, len(toks), 100)]
    wins = [(a, min(a + SPAN[chain] - 1, head)) for a in range(START[chain], head + 1, SPAN[chain])]
    jobs = [(w, c, pos) for w in wins for c in chunks for pos in (2, 3)]

    def one(ix):
        i, ((a, b), c, pos) = ix
        topics = [INITIALIZE, None, None, None]
        topics[pos] = c
        r = rpc(chain, "eth_getLogs", [{"address": POOL_MANAGER[chain], "topics": topics[:pos + 1],
                                        "fromBlock": hex(a), "toBlock": hex(b)}], i)
        return r or []

    out = []
    print(chain, "v4 jobs", len(jobs), flush=True)
    with cf.ThreadPoolExecutor(16) as ex:
        for n, logs in enumerate(ex.map(one, enumerate(jobs))):
            if n % 300 == 0:
                print(chain, "v4", n, len(out), flush=True)
            for x in logs:
                c0, c1 = "0x" + x["topics"][2][-40:], "0x" + x["topics"][3][-40:]
                t, q = (c0, c1) if c0 in tokens else (c1, c0)
                out.append(("uni_v4", x["topics"][1], t, q))
    return out


def main():
    d = pd.read_csv(ROOT / "data" / "onchain" / "ondo" / "gm_trades.csv.gz", usecols=["chain", "asset"])
    rows = []
    for chain in ("eth", "bsc"):
        tokens = sorted(set(d[d.chain == chain].asset.str.lower()))
        found = factory_pools(chain, tokens) + (v4_pools(chain, set(tokens)) if chain == "eth" else [])
        for kind, pool, t, q in found:
            if q not in QUOTES[chain]:
                continue
            sym, dec = QUOTES[chain][q]
            rows.append(dict(chain=chain, kind=kind, pool=pool.lower(), token=t, quote=q, quote_symbol=sym,
                             quote_decimals=dec, token_is_0=int(t, 16) < int(q, 16)))
        print(chain, len(tokens), "tokens", len([r for r in rows if r["chain"] == chain]), "pools", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    P = pd.DataFrame(rows).drop_duplicates(["chain", "pool"])
    P.to_csv(OUT / "pools.csv", index=False)
    print(P.groupby(["chain", "kind", "quote_symbol"]).size())


if __name__ == "__main__":
    main()
