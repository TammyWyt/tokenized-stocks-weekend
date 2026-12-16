"""Power of the two leadership tests of Section 5.1 against an injected leader.

On the calibrated leading-books design of is_montecarlo.py (Bybit, MEXC Ondo, Kraken, issuer with their measured
posting and fitted noise), one venue is made the leader: it posts around the efficient price, the others around a
path that closes a share theta of its gap per fifteen-minute grid point. For each theta, samples of n token-weekends
are drawn, and the test rejects when (a) the leader's mean information share exceeds the 97.5th percentile of its
no-leader null mean, or (b) a follower's mean loading on the leader's lagged return exceeds the 97.5th percentile of
its null. Rejection rates over 200 samples are the power. The weekday design is run the same way for the exchange.
Writes results/pw_numbers.tex.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import is_montecarlo as MC  # noqa: E402
from discovery_analysis import vecm_shares  # noqa: E402
from leadlag import loads  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
rng = np.random.default_rng(5)
M = {}
LAMS = [0.85, 1.00, 0.28, 0.37]; NOISE = [4.0, 4.0, 6.0, 6.0]; RHOS = [0.0, 0.0, 0.5, 0.8]; SD = 6
THETAS = [(1.0, "None"), (0.9, "Ninety"), (0.75, "SevenFive"), (0.5, "Half"), (0.25, "Quarter")]


def paths(leader, theta, reps, lams=LAMS, noise=NOISE, rhos=RHOS, sd=SD, n_grid=184, grid="15min"):
    out = []
    for _ in range(reps):
        P, _, _ = MC.simulate(lams, noise, sd, n_grid, grid=grid, rhos=rhos, leader=leader, theta=theta)
        r = vecm_shares(P)
        if r is None:
            continue
        P.columns = [str(c) for c in P.columns]
        ll = loads(P, "1", str(leader)) if leader != 1 else loads(P, "0", str(leader))
        out.append((r["mid"][leader], ll if ll is not None else np.nan))
    return np.array(out)


def power(null, alt, n, reps=200):
    rej = np.zeros(2)
    thr = [np.nanpercentile([np.nanmean(null[rng.integers(0, len(null), n), j]) for _ in range(1000)], 97.5) for j in range(2)]
    for _ in range(reps):
        s = alt[rng.integers(0, len(alt), n)]
        rej += [np.nanmean(s[:, 0]) > thr[0], np.nanmean(s[:, 1]) > thr[1]]
    return rej / reps


def main():
    for leader, lname in ((0, "Bybit"), (2, "Kraken")):
        null = paths(leader, 1.0, 300)
        for theta, tl in THETAS[1:]:
            alt = paths(leader, theta, 300)
            for n, nl in ((48, "FortyEight"), (20, "Twenty")):
                pw = power(null, alt, n)
                M[f"pw{lname}{tl}{nl}Is"] = f"{100 * pw[0]:.0f}"; M[f"pw{lname}{tl}{nl}Ll"] = f"{100 * pw[1]:.0f}"
            M[f"pw{lname}{tl}Share"] = f"{np.nanmean(alt[:, 0]):.2f}"; M[f"pw{lname}{tl}Load"] = f"{np.nanmean(alt[:, 1]):.2f}"
            print(lname, theta, "share %.2f (null %.2f)" % (np.nanmean(alt[:, 0]), np.nanmean(null[:, 0])), "power n=48 IS %s LL %s" % (M[f"pw{lname}{tl}FortyEightIs"], M[f"pw{lname}{tl}FortyEightLl"]))
        M[f"pw{lname}NullShare"] = f"{np.nanmean(null[:, 0]):.2f}"; M[f"pw{lname}NullLoad"] = f"{np.nanmean(null[:, 1]):.2f}"
    # weekday: the exchange as a true leader against one token book that follows it
    wl, wn, wr = [1.0, 0.9], [0.5, 6], None
    nullw = paths(0, 1.0, 400, lams=wl, noise=wn, rhos=wr, sd=6, n_grid=78, grid="5min")
    for theta, tl in THETAS[1:]:
        altw = paths(0, theta, 400, lams=wl, noise=wn, rhos=wr, sd=6, n_grid=78, grid="5min")
        M[f"pwWk{tl}Share"] = f"{np.nanmean(altw[:, 0]):.2f}"
        print("weekday", theta, "exchange share %.2f (null %.2f)" % (np.nanmean(altw[:, 0]), np.nanmean(nullw[:, 0])))
    M["pwWkNullShare"] = f"{np.nanmean(nullw[:, 0]):.2f}"
    (RES / "pw_numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")


if __name__ == "__main__":
    main()
