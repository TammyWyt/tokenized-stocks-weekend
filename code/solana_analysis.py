#!/usr/bin/env python3
"""
Ondo Global Markets on Solana.

1. Staggered start (all vault transactions, code/fetch_solana.py sigs): first trade in the dark window and
   weekly dark-window trades on Solana against the EVM chains.
2. One engine or three (sampled trades, code/solana_primary.py): log difference between a Solana trade's
   price and the nearest same-side trade of the same token on Ethereum or BNB Chain within 60 seconds.
3. Half-spreads on Solana by session (mints and redemptions of the same token within one minute).

Output: results/sol_numbers.tex
"""
import json

import numpy as np
import pandas as pd

import stocks_analysis as S

D = S.DATA / "onchain" / "solana"
M = {}


def macro(k, v):
    M[k] = v


def vault_times():
    d = pd.DataFrame([json.loads(l) for l in open(D / "ondovault_sigs.jsonl")])
    d = d[d.err.isna()].drop_duplicates("signature")
    return pd.to_datetime(d.blockTime, unit="s", utc=True).sort_values().reset_index(drop=True)


def stagger(t, df):
    dk = S.dark(t)
    first = t[dk & (t > pd.Timestamp("2026-06-01", tz="UTC"))].min()
    macro("solFirstDark", first.tz_convert(S.NY).strftime("%-d %B %Y, %H:%M"))
    macro("solFirstDarkDate", first.tz_convert(S.NY).strftime("%-d %B"))
    e0 = df[S.dark(df.time) & (df.time > pd.Timestamp("2026-06-12", tz="UTC"))].time.min()
    macro("evmFirstDark", e0.tz_convert(S.NY).strftime("%-d %B %Y, %H:%M"))
    macro("solLagDays", f"{round((first - e0) / pd.Timedelta('1D'))}")
    macro("solDarkBefore", f"{int((dk & (t < first)).sum())}")
    macro("solNSigs", f"{len(t):,}")
    macro("solSigStart", t.min().strftime("%B %Y"))
    post = t >= first
    macro("solDarkShare", f"{100 * dk[post].mean():.0f}")
    # EVM chains over the same post-Solana weeks
    e = df[df.time >= first]
    macro("evmDarkShare", f"{100 * S.dark(e.time).mean():.0f}")
    # Solana weekly dark trades in the three weeks EVM chains quoted and Solana did not
    gap = (t >= S.ENGINE_START) & (t < first)
    macro("solGapTrades", f"{int(gap.sum()):,}")
    macro("solGapDark", f"{int((gap & dk).sum())}")
    eg = df[(df.time >= S.ENGINE_START) & (df.time < first)]
    macro("evmGapDark", f"{int(S.dark(eg.time).sum()):,}")
    return first


def engine(sol, df, tol="60s"):
    rows = []
    for (tk, side), x in sol.groupby(["ticker", "side"]):
        y = df[(df.ticker == tk) & (df.side == side)][["time", "price", "chain"]].sort_values("time")
        if y.empty:
            continue
        j = pd.merge_asof(x.sort_values("time")[["time", "price", "w"]], y.rename(columns={"price": "p2", "time": "t2"}),
                          left_on="time", right_on="t2", direction="nearest", tolerance=pd.Timedelta(tol)).dropna()
        j["d"] = 1e4 * np.log(j.price / j.p2)
        j["ticker"], j["side"] = tk, side
        rows.append(j)
    J = pd.concat(rows)
    J["dark"] = S.dark(J.time)
    J["lag"] = (J.time - J.t2).dt.total_seconds().abs()
    macro("solEngN", f"{len(J):,}")
    macro("solEngMedAbs", f"{J.d.abs().median():.1f}")
    macro("solEngMed", f"{J.d.median():.1f}")
    macro("solEngWithinFive", f"{100 * (J.d.abs() <= 5).mean():.0f}")
    z = J[J.lag <= 5]
    macro("solEngFiveSecN", f"{len(z):,}")
    macro("solEngFiveSecMedAbs", f"{z.d.abs().median():.1f}")
    d = J[J.dark]
    macro("solEngDarkN", f"{len(d):,}")
    macro("solEngDarkMedAbs", f"{d.d.abs().median():.1f}" if len(d) else "--")
    return J


def spreads(sol, first):
    hs = S.half_spreads(sol.assign(asset=sol.ticker), "1min")
    hs["sol_post"] = hs.time >= first
    for lab, z in (("Reg", hs[(hs.session == "regular")]), ("Ext", hs[hs.session == "extended"]),
                   ("Wk", hs[(hs.session == "weekend") & hs.sol_post])):
        macro(f"solHS{lab}", f"{1e4 * z.hs.median():.1f}" if len(z) else "--")
        macro(f"solHS{lab}N", f"{len(z):,}")
    return hs


def main():
    df = S.primary()
    sol = pd.read_csv(D / "sol_trades.csv.gz", parse_dates=["time"])
    macro("solNTrades", f"{len(sol):,}")
    macro("solNTickers", f"{sol.ticker.nunique()}")
    macro("solNUsers", f"{sol.user.nunique():,}")
    t = vault_times()
    first = stagger(t, df)
    engine(sol, df)
    spreads(sol, first)
    (S.RES / "sol_numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")
    print(M)


if __name__ == "__main__":
    main()
