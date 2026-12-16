#!/usr/bin/env python3
"""
Ondo Global Markets primary trades on Solana from the transactions fetched by code/fetch_solana.py.

A trade is a MintWithUsdc or RedeemForUsdc instruction of program XzTT4...ondogm. The signer is the user;
the stock token is the "...ondo" mint (other than USDon) whose balance changes for the signer, and the price
is the signer's USDC change over the token quantity, so it includes the issuer's spread as on the EVM chains.
Tickers come from each mint's Token-2022 metadata (symbol minus the "on" suffix).

Trades are fetched in tiers (code/sample_solana.py); w is the inverse of the share of each tier fetched.
Output: data/onchain/solana/sol_trades.csv.gz
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "onchain" / "solana"
USDC = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
USDON = "ZPFtoCe7WWqG4N3ZFRccS8T9SMBeHsd1Vmgv2i7ondo"
RPC = "https://solana-rpc.publicnode.com"


def symbols(mints):
    f = D / "symbols.json"
    known = json.loads(f.read_text()) if f.exists() else {}
    for m in mints:
        if m in known:
            continue
        r = requests.post(RPC, json={"jsonrpc": "2.0", "id": 1, "method": "getAccountInfo",
                                     "params": [m, {"encoding": "jsonParsed"}]}, timeout=30).json()
        ext = r["result"]["value"]["data"]["parsed"]["info"].get("extensions", [])
        meta = next((e["state"] for e in ext if e.get("extension") == "tokenMetadata"), {})
        known[m] = meta.get("symbol", "")
    f.write_text(json.dumps(known, indent=0))
    return known


def main():
    rows = []
    for l in open(D / "ondovault_txs.jsonl"):
        r = json.loads(l)
        ins = r["ins"][0] if r["ins"] else ""
        if ins not in ("MintWithUsdc", "RedeemForUsdc"):
            continue
        me = [x for x in r["d"] if x[1] == r["signer"]]
        stock = [x for x in me if x[0].endswith("ondo") and x[0] != USDON]
        cash = sum(x[2] for x in me if x[0] == USDC)
        if len(stock) != 1 or cash == 0:
            continue
        q = abs(stock[0][2])
        rows.append(dict(sig=r["sig"], ts=r["ts"], user=r["signer"], mint=stock[0][0],
                         side=0 if ins == "MintWithUsdc" else 1, quantity=q, usd=abs(cash), price=abs(cash) / q))
    T = pd.DataFrame(rows).drop_duplicates("sig")
    sym = symbols(sorted(T.mint.unique()))
    T["ticker"] = T.mint.map(sym).str.replace(r"on$", "", regex=True)
    T["time"] = pd.to_datetime(T.ts, unit="s", utc=True)
    T["chain"] = "sol"
    T = T[T.time < pd.Timestamp("2026-10-17", tz="UTC")]   # SAMPLE_END of code/stocks_analysis.py
    # inverse-probability weights from the tiers of code/sample_solana.py
    order = (D / "ondovault_order.txt").read_text().split()
    tier = {}
    sizes = [int(x) for x in (D / "ondovault_tiers.txt").read_text().split()]
    edges = np.cumsum([0] + sizes)
    for k in range(len(sizes)):
        for s in order[edges[k]:edges[k + 1]]:
            tier[s] = k
    T["tier"] = T.sig.map(tier)
    got = T.groupby("tier").size()
    share = {k: got.get(k, 0) / sizes[k] * (1 if k < 2 else 0.10) for k in range(len(sizes))}
    T["w"] = 1 / T.tier.map(share)
    T.to_csv(D / "sol_trades.csv.gz", index=False)
    print(len(T), T.ticker.nunique(), T.groupby("tier").size().to_dict(), {k: round(v, 3) for k, v in share.items()})


if __name__ == "__main__":
    main()
