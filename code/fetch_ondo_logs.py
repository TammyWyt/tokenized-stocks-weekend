#!/usr/bin/env python3
"""
Event logs on Ethereum by address and topic0 via eth_getLogs on a free public RPC (rpc.mevblocker.io,
no key; returns blockTimestamp), in adaptive block windows. Default: Ondo Global Markets'
GMTokenManager TradeExecuted events, which record every primary mint and redemption at the issuer's
attested price. Resumable.

Output: data/onchain/ondo/<name>.jsonl (raw logs).
Usage: python3 code/fetch_ondo_logs.py NAME ADDRESS[,ADDRESS...] [TOPIC0|-] [START_BLOCK] [END_BLOCK]
Set CHAIN=bsc or CHAIN=arb in the environment for other chains (output name is prefixed with the chain).
"""
import json
import sys
import time
from pathlib import Path

import os

import requests

ROOT = Path(__file__).resolve().parent.parent
CHAINS = {   # chain -> (public RPC without key, maximum getLogs block range)
    "eth": ("https://rpc.mevblocker.io", 20_000),
    "bsc": ("https://bsc.rpc.blxrbdn.com", 5_000),
    "arb": ("https://arb1.arbitrum.io/rpc", 50_000),
}
CHAIN = os.environ.get("CHAIN", "eth")
RPC = CHAINS[CHAIN][0]
GM = "0x2c158BC456e027b2AfFCCadF1BDBD9f5fC4c5C8c"
TRADE_EXECUTED = "0xdfe4debbd7bc491e9db43820916e30a4ef9490863fc22b1e79e2f76013901035"


def rpc(method, params):
    for attempt in range(10):
        try:
            j = requests.post(RPC, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, timeout=120).json()
            if "result" in j:
                return j["result"], None
            msg = str(j.get("error"))
            if "range" in msg or "too many" in msg.lower() or "limit" in msg.lower() or \
                    ("unavailable" in msg and attempt >= 1):
                return None, msg
        except Exception:  # noqa: BLE001
            pass
        time.sleep(min(3 * 2 ** attempt, 120))
    raise RuntimeError(f"{method} failed: {params}")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "gm_trades"
    addrs = (sys.argv[2] if len(sys.argv) > 2 else GM).split(",")
    topic = sys.argv[3] if len(sys.argv) > 3 else TRADE_EXECUTED
    start = int(sys.argv[4]) if len(sys.argv) > 4 else 22_900_000
    end = int(sys.argv[5]) if len(sys.argv) > 5 else int(rpc("eth_blockNumber", [])[0], 16) - 10
    out = ROOT / "data" / "onchain" / "ondo" / (f"{name}.jsonl" if CHAIN == "eth" else f"{CHAIN}_{name}.jsonl")
    state = out.with_suffix(".next")
    frm = int(state.read_text()) if state.exists() else start
    span = MAXSPAN = CHAINS[CHAIN][1]
    filt = {"address": addrs if len(addrs) > 1 else addrs[0]}
    if topic and topic != "-":
        filt["topics"] = [topic]
    with open(out, "a") as f:
        while frm <= end:
            to = min(frm + span - 1, end)
            logs, err = rpc("eth_getLogs", [{**filt, "fromBlock": hex(frm), "toBlock": hex(to)}])
            if logs is None:              # too many results or range too large: halve the window
                span = max(span // 2, 1)
                continue
            for x in logs:
                f.write(json.dumps(x) + "\n")
            f.flush()
            frm = to + 1
            state.write_text(str(frm))
            print(f"{to} logs {len(logs)} span {span}", flush=True)
            if len(logs) < 3000 and span < MAXSPAN:
                span *= 2
            time.sleep(0.2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
