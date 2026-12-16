#!/usr/bin/env python3
"""
Counterfactual attestation lifetimes (Prop. 4 as a design choice).

Under a lifetime tau, an opposite attestation signed `lag` seconds before a trade's own signature is still
executable only if lag < tau, so a crossing survives only if lag < tau; and a trade that executed `age`
seconds after its signature would have failed if age > tau and the user would have had to request again.
For each chain and tau we report the crossing rate, the value of same-user crossed round trips (gap times
the smaller leg, before gas), and the share of trades and of value that would have failed. Whole sample,
largest episode excluded, as in Table tab:crossed.

Output: results/lt_numbers.tex, results/tab_lifetime.tex
"""
import numpy as np
import pandas as pd

import stocks_analysis as S

TAUS = {"eth": [32, 24, 15, 10, 5], "bsc": [15, 10, 5, 3]}
M = {}


def main():
    df = S.primary()
    T = S.crossed_trades(df, start=df.time.min() - pd.Timedelta("1s"))
    E = S.episodes(T[T.post])
    big = E.iloc[0]
    T = T[~((T.time >= big.start) & (T.time <= big.end))].copy()
    T["age"] = (T.time - T.signed).dt.total_seconds()
    T["leg"] = np.minimum(T.usd, T.o_usd.fillna(0))
    rows = []
    for ch, taus in TAUS.items():
        z = T[T.chain == ch]
        for tau in taus:
            ok = z.age <= tau                                         # fills that survive
            cross = z.cross & (z.lag < tau) & ok
            # count each opposite attestation once, as for the same-user value in the text
            same = z[cross & z.same_user].sort_values("time").drop_duplicates(["asset", "o_signed", "o_price", "o_user"]).index
            rows.append(dict(chain=ch, tau=tau, n=len(z), cross=100 * cross.sum() / max(ok.sum(), 1),
                             ncross=int(cross.sum()), same_k=(z.gap.loc[same] / 1e4 * z.leg.loc[same]).sum() / 1e3,
                             fail=100 * (~ok).mean(), fail_usd=100 * z.usd[~ok].sum() / z.usd.sum()))
    R = pd.DataFrame(rows)
    print(R.round(3).to_string())
    for _, r in R.iterrows():
        tag = f"{'Eth' if r.chain == 'eth' else 'Bsc'}{['Zero', 'One', 'Two', 'Three', 'Four', 'Five'][TAUS[r.chain].index(r.tau)]}"
        M[f"lt{tag}Tau"] = f"{r.tau}"
        M[f"lt{tag}Cross"] = f"{r.cross:.2f}"
        M[f"lt{tag}N"] = f"{r.ncross:,}"
        M[f"lt{tag}Same"] = f"{r.same_k:.1f}"
        M[f"lt{tag}Fail"] = f"{r.fail:.1f}"
        M[f"lt{tag}FailUSD"] = f"{r.fail_usd:.1f}"
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\caption{Counterfactual attestation lifetimes $\tau$ in seconds; the first row of each chain is the actual one. Crossed: share of trades that cross a still-valid opposite attestation. Same-user: value of same-user crossed round trips, \$k. Failed: share of trades and of value executed more than $\tau$ after signing. Largest episode excluded.}",
             r"\label{tab:lifetime}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Chain & $\tau$ & Crossed & Same-user & Failed & Failed value \\", r"\midrule"]
    last = None
    for _, r in R.iterrows():
        name = {"eth": "Ethereum", "bsc": "BNB Chain"}[r.chain]
        lines.append(f"{name if name != last else ''} & {r.tau} & {r.cross:.2f} & {r.same_k:.1f} & {r.fail:.1f} & {r.fail_usd:.1f} \\\\")
        last = name
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (S.RES / "tab_lifetime.tex").write_text("\n".join(lines) + "\n")
    (S.RES / "lt_numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")


if __name__ == "__main__":
    main()
