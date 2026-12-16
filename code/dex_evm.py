#!/usr/bin/env python3
"""
Decode the swaps fetched by code/fetch_dex_evm.py into trades of Ondo tokens on Ethereum and BNB Chain DEXs.

Price = |quote amount| / |token amount| in USD; WETH and ETH legs are priced at the hourly ETH close (bar end),
WBNB legs at the hourly BNB close. A swap's side is "buy" when the trader receives the Ondo token. Block
times missing from a log are interpolated from the (block, time) pairs of the primary trades on that chain.

The v3 and v4 events also give the pool's price after the swap (sqrtPriceX96), free of the fee and of the
swap's own price impact: mid is that price in USD per token, and fee_bp the pool's fee tier (v4: from the
event; v3: from each pool's fee()).

Output: data/dex_evm/dex_trades.csv.gz (chain, time, block, tx, pool, kind, token, ticker, quote_symbol,
qty, usd, price, mid, fee_bp, side).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "dex_evm"


def s256(h):
    v = int(h, 16)
    return v - (1 << 256) if v >= 1 << 255 else v


def hourly(sym):
    f = ROOT / "data" / "stocks" / f"{sym}_1h.json"
    if not f.exists():
        return None
    j = json.loads(f.read_text())["chart"]["result"][0]
    t = pd.to_datetime(j["timestamp"], unit="s", utc=True) + pd.Timedelta("1h")
    return pd.Series(j["indicators"]["quote"][0]["close"], index=t).dropna().sort_index()


def v3_fees(pools):
    """fee() of each Uniswap v3 pool on Ethereum, in hundredths of a basis point (one batched request)."""
    body = [{"jsonrpc": "2.0", "id": i, "method": "eth_call", "params": [{"to": p, "data": "0xddca3f43"}, "latest"]}
            for i, p in enumerate(pools)]
    r = requests.post("https://ethereum-rpc.publicnode.com", json=body, timeout=60).json()
    got = {x["id"]: x.get("result") for x in r}
    return {p: int(got[i], 16) for i, p in enumerate(pools) if got.get(i)}


def main():
    P = pd.read_csv(D / "pools.csv")
    gm = pd.read_csv(ROOT / "data" / "onchain" / "ondo" / "gm_trades.csv.gz", usecols=["chain", "asset", "symbol", "block", "ts"])
    tick = dict(zip(gm.asset.str.lower(), gm.symbol.str.upper().str.replace(r"ON$", "", regex=True)))
    out = []
    for chain in ("eth", "bsc"):
        f = D / f"{chain}_swaps.jsonl"
        if not f.exists():
            continue
        Pc = P[P.chain == chain].set_index("pool")
        fees = v3_fees(list(Pc[Pc.kind == "uni_v3"].index)) if chain == "eth" else {}
        bt = gm[gm.chain == chain].drop_duplicates("block").sort_values("block")
        rows = []
        for l in open(f):
            x = json.loads(l)
            kind_key = x["topics"][1].lower() if x["address"].lower() == "0x000000000004444c5dc75cb358380d2e3de08a90" else x["address"].lower()
            if kind_key not in Pc.index:
                continue
            p = Pc.loc[kind_key]
            w = [x["data"][2 + 64 * i: 2 + 64 * (i + 1)] for i in range((len(x["data"]) - 2) // 64)]
            if p.kind in ("uni_v2", "cake_v2"):
                a0 = int(w[0], 16) - int(w[2], 16)   # pool receives (+) / pays (-) token0
                a1 = int(w[1], 16) - int(w[3], 16)
            elif p.kind == "uni_v4":
                a0, a1 = -s256(w[0]), -s256(w[1])     # v4 deltas are the swapper's; flip to the pool's view
            else:
                a0, a1 = s256(w[0]), s256(w[1])
            tok, quo = (a0, a1) if p.token_is_0 else (a1, a0)
            if tok == 0 or quo == 0:
                continue
            mid, fee, liq, sqrtp = np.nan, np.nan, np.nan, np.nan
            if p.kind in ("uni_v3", "cake_v3", "uni_v4") and len(w) >= 3:
                sqrtp = int(w[2], 16) / 2 ** 96
                pr = sqrtp ** 2                                    # token1 per token0, raw units
                if pr > 0:
                    q_per_t = pr if p.token_is_0 else 1 / pr
                    mid = q_per_t * 10 ** (18 - int(p.quote_decimals))
                fee = int(w[5], 16) / 100 if p.kind == "uni_v4" and len(w) >= 6 else fees.get(kind_key, np.nan) / 100
                liq = float(int(w[3], 16)) if len(w) >= 4 else np.nan   # in-range liquidity after the swap
            rows.append(dict(chain=chain, block=int(x["blockNumber"], 16),
                             ts=int(x["blockTimestamp"], 16) if x.get("blockTimestamp") else np.nan,
                             tx=x["transactionHash"], li=int(x["logIndex"], 16), pool=kind_key, kind=p.kind,
                             token=p.token, quote_symbol=p.quote_symbol, qty=abs(tok) / 1e18,
                             quote=abs(quo) / 10 ** int(p.quote_decimals), mid_q=mid, fee_bp=fee,
                             liq=liq, sqrtp=sqrtp, token_is_0=bool(p.token_is_0), qdec=int(p.quote_decimals),
                             side="buy" if tok < 0 else "sell"))
        if not rows:
            continue
        T = pd.DataFrame(rows).drop_duplicates(["tx", "li"])
        miss = T.ts.isna()
        T.loc[miss, "ts"] = np.interp(T.loc[miss, "block"], bt.block, bt.ts)
        T["time"] = pd.to_datetime(T.ts.astype(int), unit="s", utc=True)
        out.append(T)
    T = pd.concat(out, ignore_index=True)
    fx = {"WETH": hourly("ETH-USD"), "ETH": hourly("ETH-USD"), "WBNB": hourly("BNB-USD")}
    T["usd"] = T.quote
    T["mid"] = T.mid_q
    for sym, s in fx.items():
        m = T.quote_symbol == sym
        if not m.any():
            continue
        if s is None:
            T = T[~m]
            continue
        i = s.index.searchsorted(T.loc[m, "time"], side="right") - 1   # last closed bar
        T.loc[m, "usd"] = T.loc[m, "quote"].values * s.values[np.clip(i, 0, None)]
        T.loc[m, "mid"] = T.loc[m, "mid_q"].values * s.values[np.clip(i, 0, None)]
    T["price"] = T.usd / T.qty
    T["ticker"] = T.token.map(tick)
    T = T.drop(columns=["mid_q"])
    T.to_csv(D / "dex_trades.csv.gz", index=False)
    print(len(T), T.groupby(["chain", "kind", "quote_symbol"]).agg(n=("usd", "size"), usd=("usd", "sum")).round(0))


if __name__ == "__main__":
    main()
