#!/usr/bin/env python3
"""
ERC-20 Transfer logs of whole transactions, from receipts read on a free public RPC (batched
eth_getTransactionReceipt), so that the cash leg of each tokenized-stock trade can be matched and an
execution price computed. Also keeps the transaction's sender (from) and target (to).

Input: a text file of transaction hashes. Output: data/onchain/ondo/receipts_<name>.jsonl, one object
per transaction with {tx, from, to, block, transfers: [[token, from, to, amount_raw], ...]}. Resumable.
Usage: python3 code/fetch_receipts.py NAME HASHFILE
"""
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RPC = "https://rpc.mevblocker.io"
TRANSFER = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
BATCH = 20


def batch(hashes):
    body = [{"jsonrpc": "2.0", "id": i, "method": "eth_getTransactionReceipt", "params": [h]}
            for i, h in enumerate(hashes)]
    for attempt in range(10):
        try:
            r = requests.post(RPC, json=body, timeout=120).json()
            if isinstance(r, list) and all("result" in x and x["result"] for x in r):
                return [x["result"] for x in sorted(r, key=lambda x: x["id"])]
        except Exception:  # noqa: BLE001
            pass
        time.sleep(min(3 * 2 ** attempt, 120))
    raise RuntimeError("receipts failed")


def main():
    name, hashfile = sys.argv[1], sys.argv[2]
    out = ROOT / "data" / "onchain" / "ondo" / f"receipts_{name}.jsonl"
    done = {json.loads(line)["tx"] for line in open(out)} if out.exists() else set()
    todo = [h.strip() for h in open(hashfile) if h.strip() and h.strip() not in done]
    print(f"{len(todo)} to fetch", flush=True)
    with open(out, "a") as f:
        for i in range(0, len(todo), BATCH):
            for rc in batch(todo[i:i + BATCH]):
                tr = [[lg["address"].lower(), "0x" + lg["topics"][1][-40:], "0x" + lg["topics"][2][-40:], int(lg["data"][:66], 16)]
                      for lg in rc["logs"] if lg["topics"] and lg["topics"][0] == TRANSFER and len(lg["topics"]) == 3
                      and len(lg["data"]) >= 66]
                f.write(json.dumps({"tx": rc["transactionHash"], "from": rc["from"], "to": rc["to"],
                                    "block": int(rc["blockNumber"], 16), "transfers": tr}) + "\n")
            f.flush()
            if i % 2000 == 0:
                print(f"{i + BATCH}/{len(todo)}", flush=True)
            time.sleep(0.2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
