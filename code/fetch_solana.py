#!/usr/bin/env python3
"""
Primary trades of tokenized stocks on Solana from public RPCs (no keys).

  python3 code/fetch_solana.py sigs  NAME ADDRESS     page getSignaturesForAddress back to genesis
  python3 code/fetch_solana.py txs   NAME [WORKERS]   fetch each successful transaction (jsonParsed)

NAME=ondo:   ADDRESS = Ondo Global Markets program XzTT4XB8m7sLD2xi6snefSasaswsKCxx5Tifjondogm
             (instructions MintWithUsdc / Redeem..., each verifying a signed attestation)
NAME=backed: ADDRESS = the mint authority of Backed's xStocks

Each transaction is reduced to: signature, slot, block time, signer, instruction names from the program
logs, and token balance changes per (mint, owner). Output: data/onchain/solana/<NAME>_sigs.jsonl and
<NAME>_txs.jsonl (resumable).
"""
import concurrent.futures as cf
import itertools
import json
import sys
import threading
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "onchain" / "solana"
OUT.mkdir(parents=True, exist_ok=True)
RPCS = ["https://api.mainnet-beta.solana.com", "https://solana-rpc.publicnode.com", "https://solana-rpc.web.helium.io"]
RATE = {RPCS[0]: 0.5, RPCS[1]: 36.0, RPCS[2]: 0.08}   # helium: about 300 calls an hour   # requests per second each endpoint allows without a key
_rr = itertools.cycle([RPCS[0]] * 19 + [RPCS[2]])   # archives; publicnode keeps about two days
_lock = threading.Lock()
_next = {u: 0.0 for u in RPCS}


def _wait(u):
    with _lock:
        t = max(time.time(), _next[u])
        _next[u] = t + 1 / RATE[u]
    time.sleep(max(0.0, t - time.time()))


def rpc(method, params, url=None):
    for i in range(10):
        with _lock:
            u = url or next(_rr)
        _wait(u)
        try:
            r = requests.post(u, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, timeout=60)
            if r.status_code == 429:
                time.sleep(5 + 5 * i)
                continue
            j = r.json()
            if "error" in j:
                time.sleep(1 + i)
                continue
            return j["result"]
        except Exception:  # noqa: BLE001
            time.sleep(1 + i)
    return None


def sigs(name, address):
    f = OUT / f"{name}_sigs.jsonl"
    before = None
    if f.exists():
        last = f.read_text().strip().splitlines()
        if last:
            before = json.loads(last[-1])["signature"]
    n = 0
    with open(f, "a") as fh:
        while True:
            p = {"limit": 1000}
            if before:
                p["before"] = before
            s = None
            for _ in range(5):   # an empty page after retries marks the end of the history
                s = rpc("getSignaturesForAddress", [address, p], RPCS[0])
                if s:
                    break
                time.sleep(10)
            if not s:
                print("END", flush=True)
                break
            for x in s:
                fh.write(json.dumps({k: x[k] for k in ("signature", "slot", "blockTime", "err")}) + "\n")
            n += len(s)
            before = s[-1]["signature"]
            print(n, time.strftime("%Y-%m-%d", time.gmtime(s[-1]["blockTime"] or 0)), flush=True)


def reduce(sig, t):
    m = t["meta"]
    keys = [a["pubkey"] if isinstance(a, dict) else a for a in t["transaction"]["message"]["accountKeys"]]
    ins = [l.split("Instruction: ", 1)[1] for l in (m.get("logMessages") or []) if "Program log: Instruction: " in l]
    bal = {}
    for side, arr in (("pre", m.get("preTokenBalances") or []), ("post", m.get("postTokenBalances") or [])):
        for b in arr:
            k = (b["mint"], b.get("owner"))
            bal.setdefault(k, [0.0, 0.0])[side == "post"] = float(b["uiTokenAmount"]["uiAmountString"] or 0)
    d = [[k[0], k[1], v[1] - v[0]] for k, v in bal.items() if v[1] != v[0]]
    return {"sig": sig, "slot": t["slot"], "ts": t["blockTime"], "signer": keys[0], "ins": ins, "d": d}


def txs(name, workers=16):
    src = [json.loads(l) for l in open(OUT / f"{name}_sigs.jsonl")]
    want = [x["signature"] for x in src if x["err"] is None]
    order = OUT / f"{name}_order.txt"   # optional priority order (code/sample_solana.py)
    if order.exists():
        want = order.read_text().split()
    f = OUT / f"{name}_txs.jsonl"
    done = set()
    if f.exists():
        done = {json.loads(l)["sig"] for l in open(f)}
    todo = [s for s in dict.fromkeys(want) if s not in done]
    print(len(want), "ok sigs;", len(todo), "to fetch", flush=True)

    def one(sig):
        t = rpc("getTransaction", [sig, {"encoding": "jsonParsed", "maxSupportedTransactionVersion": 0}])
        return None if t is None else reduce(sig, t)

    n = 0
    with open(f, "a") as fh, cf.ThreadPoolExecutor(workers) as ex:
        for r in ex.map(one, todo):
            if r:
                fh.write(json.dumps(r) + "\n")
            n += 1
            if n % 2000 == 0:
                print(n, flush=True)
                fh.flush()


if __name__ == "__main__":
    if sys.argv[1] == "sigs":
        sigs(sys.argv[2], sys.argv[3])
    else:
        txs(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
