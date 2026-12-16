"""Monte Carlo of the information-share pipeline under A1 and A2: what the estimator gives when no venue leads.

Every simulated venue posts the same efficient random walk plus its own noise; venue k posts a new price at a grid
point with probability lambda_k (the measured share of grid points with a new price), spread over three fine ticks per
grid point; prices are carried forward on the paper's grid and the shares are estimated exactly as in
discovery_analysis.py (vecm_shares on the carried-forward grid, and on refresh-time samples). No venue moves first, so
any spread in the estimated shares comes from posting and noise alone.

Noise is calibrated two ways:
  roll    i.i.d. noise with sd half the venue's Roll spread (bounce only)
  cal     AR(1) noise whose sd and persistence, together with a common efficient-price sd, reproduce each venue's
          measured posting rate, one- and three-hour variance ratios and return sd on the token-weekends of the
          system being compared (the leading-books system, n = 48; the perpetual system, n = 20)
Designs
  Roll, Cal       Bybit, MEXC Ondo, Kraken, issuer (the leading-books system)
  CalPerp         perpetual, Bybit, MEXC Ondo, Kraken (the perpetual system), the perpetual a direct low-noise observer
  AvgPerp         the same system with the perpetual posting every tick the inverse-variance average of the three
                  books' current (carried) prices plus small noise: Proposition 3.1(iii), averaging case with stale sources
  Wk              the exchange against one token book on a regular session's five-minute grid
On the Cal paths the within-system regression of share on posting and on noise (one minus the one-hour ratio) is run
as in panel_fixes.py, giving its null slopes. Writes results/mc_numbers.tex.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from discovery_analysis import vecm_shares, refresh_grid, variance_ratio  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
rng = np.random.default_rng(7)
M = {}
NUM = ["Zero", "One", "Two", "Three", "Four"]
SUB = 3


def f(x, nd=2):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def ar1(n, sd, rho):
    e = rng.standard_normal(n) * sd * np.sqrt(1 - rho ** 2)
    x = np.empty(n); x[0] = rng.standard_normal() * sd
    for i in range(1, n):
        x[i] = rho * x[i - 1] + e[i]
    return x


def simulate(lams, noise_bp, sd_bp, n_grid, grid="15min", rhos=None, avg=None, every=None, leader=None, theta=None):
    """One path. lams: grid-level posting shares; noise_bp: noise sd (bp, or Roll spread when rhos is None);
    avg: index of a venue that posts every tick the inverse-variance average of the others' carried prices."""
    n = n_grid * SUB
    v = np.cumsum(rng.standard_normal(n) * sd_bp / np.sqrt(SUB) / 1e4) + np.log(100)
    # an injected leader: venue `leader` posts around v, the others around a follower path that closes a share theta of
    # its gap to v per grid point (partial adjustment), so the leader moves first
    fpath = v
    if leader is not None and theta is not None and theta < 1:
        th = 1 - (1 - theta) ** (1 / SUB)
        fpath = np.empty(n); fpath[0] = v[0]
        for i in range(1, n):
            fpath[i] = fpath[i - 1] + th * (v[i] - fpath[i - 1])
    t0 = pd.Timestamp("2026-01-02 20:00", tz="UTC")
    times = t0 + pd.Timedelta(grid) / SUB * np.arange(1, n + 1)
    ser, carried, sds = {}, {}, {}
    for k, (lam, nb) in enumerate(zip(lams, noise_bp)):
        if k == avg:
            continue
        lam_t = 1 - (1 - min(lam, 0.999999)) ** (1 / SUB)
        post = rng.random(n) < lam_t
        if every and every.get(k):
            # deterministic schedule: a new price exactly every `every[k]` grid points, on the grid point (hourly closes)
            post = np.zeros(n, bool); post[SUB * every[k] - 1::SUB * every[k]] = True
        post[0] = True
        noise = rng.standard_normal(n) * nb / 1e4 / 2 if rhos is None else ar1(n, nb / 1e4, rhos[k])
        p = (v if (leader is None or k == leader) else fpath) + noise
        ser[k] = pd.Series(np.exp(p[post]), index=times[post])
        idx_last = np.maximum.accumulate(np.where(post, np.arange(n), 0))
        carried[k] = p[idx_last]
        sds[k] = max(nb / 1e4 / (2 if rhos is None else 1), 1e-6)
    if avg is not None:
        w = np.array([1 / sds[k] ** 2 for k in carried]); w /= w.sum()
        pa = sum(wk * carried[k] for wk, k in zip(w, carried)) + rng.standard_normal(n) * noise_bp[avg] / 1e4
        ser[avg] = pd.Series(np.exp(pa), index=times)
    idx = pd.date_range(t0 + pd.Timedelta(grid), t0 + pd.Timedelta(grid) * n_grid, freq=grid, tz="UTC")
    cols = {k: np.log(ser[k].reindex(ser[k].index.union(idx)).ffill().reindex(idx).values) for k in sorted(ser)}
    return pd.DataFrame(cols, index=idx).dropna(), ser, (t0, idx[-1])


def run(design, lams, noise, sd_v, n_grid, reps, grid="15min", n_emp=None, rhos=None, avg=None, h1=False):
    mids, los, his, refs, rows = [], [], [], [], []
    for r_ in range(reps):
        P, ser, (t0, t1) = simulate(lams, noise, sd_v, n_grid, grid, rhos, avg)
        res = vecm_shares(P)
        if res is not None:
            mids.append(res["mid"]); los.append(res["lo"]); his.append(res["hi"])
            if h1:
                for j, k in enumerate(P.columns):
                    p = P[k].values
                    rows.append(dict(path=r_, mid=res["mid"][j], upd=(np.diff(p) != 0).mean(), noise=max(0.0, 1 - variance_ratio(p, 4))))
        Pr, _ = refresh_grid(ser, t0, t1, grid, min_updates=0.0)
        if Pr.shape[1] == len(lams):
            rr = vecm_shares(Pr, lags=1)
            if rr is not None:
                refs.append(rr["mid"])
    mids, los, his, refs = map(np.array, (mids, los, his, refs))
    for j in range(len(lams)):
        key = f"mc{design}"
        M[f"{key}Mid{NUM[j]}"] = f(mids[:, j].mean()); M[f"{key}Lo{NUM[j]}"] = f(los[:, j].mean()); M[f"{key}Hi{NUM[j]}"] = f(his[:, j].mean())
        M[f"{key}Ref{NUM[j]}"] = f(refs[:, j].mean()) if len(refs) else "--"
        if n_emp:
            d = [mids[rng.integers(0, len(mids), n_emp), j].mean() for _ in range(2000)]
            M[f"{key}Mid{NUM[j]}Lo"] = f(np.percentile(d, 2.5)); M[f"{key}Mid{NUM[j]}Hi"] = f(np.percentile(d, 97.5))
    M[f"mc{design}Reps"] = f"{len(mids)}"
    print(design, "grid", mids.mean(0).round(2), "lo", los.mean(0).round(2), "hi", his.mean(0).round(2), "refresh", refs.mean(0).round(2) if len(refs) else None)
    if h1 and rows:
        R = pd.DataFrame(rows)
        for c in ("mid", "upd", "noise"):
            R[c + "_w"] = R[c] - R.groupby("path")[c].transform("mean")
        b = np.linalg.lstsq(np.c_[R.upd_w, R.noise_w], R.mid_w, rcond=None)[0]
        M[f"mc{design}HOneUpd"] = f(b[0]); M[f"mc{design}HOneNoise"] = f(b[1])
        print(design, "null H1 slopes upd %.2f noise %.2f" % tuple(b))


def single(lam, nb, rho, sd_v, reps=40):
    out = []
    for _ in range(reps):
        P, _, _ = simulate([lam], [nb], sd_v, 184, rhos=[rho])
        p = P[0].values
        out.append((variance_ratio(p, 4), variance_ratio(p, 12), np.std(np.diff(p)) * 1e4))
    return np.nanmedian(np.array(out), axis=0)


def calibrate(targets, sds=(3, 4, 5, 6, 7)):
    """Common efficient sd and per-venue AR(1) noise matching each venue's (posting, VR 1h, VR 3h, sd)."""
    best_all = None
    for sd_v in sds:
        cal, tot = {}, 0.0
        for v, (lam, t3, t12, tsd) in targets.items():
            best = None
            for rho in (0.0, 0.5, 0.8, 0.9, 0.95):
                for nb in (0.5, 1, 2, 3, 4, 6, 8, 10, 12, 15, 20):
                    m3, m12, msd = single(lam, nb, rho, sd_v)
                    loss = (m3 - t3) ** 2 + (m12 - t12) ** 2 + ((msd - tsd) / tsd) ** 2 / 4
                    if best is None or loss < best[0]:
                        best = (loss, nb, rho, m3, m12, msd)
            cal[v] = best; tot += best[0]
        if best_all is None or tot < best_all[0]:
            best_all = (tot, sd_v, cal)
    tot, sd_v, cal = best_all
    for v, b in cal.items():
        print("  cal", v, "noise %.1f bp rho %.2f -> vr1h %.2f vr3h %.2f sd %.1f (target %s)" % (b[1], b[2], b[3], b[4], b[5], targets[v]))
    return sd_v, cal


def main():
    # roll-noise null for the leading-books system (posting from the full systems, Roll spreads)
    run("Roll", [0.63, 1.00, 0.33, 0.46], [12, 7, 20, 4], 8, 184, 400, n_emp=48)
    # calibrated null on the leading-books system's own 48 token-weekends (posting, VR 1h, VR 3h, sd)
    lead = {"bybit_x": (0.85, 0.77, 0.59, 7.1), "mexc_on": (1.00, 0.65, 0.56, 8.7), "kraken": (0.28, 0.83, 0.77, 6.4), "issuer": (0.37, 0.89, 0.72, 6.8)}
    sd_l, cal_l = calibrate(lead)
    o = list(lead)
    M["mcCalSd"] = f(sd_l, 0)
    for v in o:
        tag = "".join(p_.capitalize() for p_ in v.split("_"))
        M[f"mcCal{tag}Noise"] = f(cal_l[v][1], 1); M[f"mcCal{tag}Rho"] = f(cal_l[v][2], 2)
    run("Cal", [lead[v][0] for v in o], [cal_l[v][1] for v in o], sd_l, 184, 400, n_emp=48, rhos=[cal_l[v][2] for v in o], h1=True)
    # the perpetual system on its own 20 token-weekends
    perp = {"hl_perp": (0.99, 0.97, 0.90, 4.5), "bybit_x": (0.66, 1.00, 0.89, 4.5), "mexc_on": (1.00, 0.58, 0.50, 9.0), "kraken": (0.42, 0.86, 0.79, 4.4)}
    sd_p, cal_p = calibrate(perp)
    op = list(perp)
    M["mcCalPerpSd"] = f(sd_p, 0)
    run("CalPerp", [perp[v][0] for v in op], [cal_p[v][1] for v in op], sd_p, 184, 400, n_emp=20, rhos=[cal_p[v][2] for v in op])
    # the perpetual as Proposition 3.1(iii), averaging case: the inverse-variance average of the three books' carried prices plus noise
    run("AvgPerp", [perp[v][0] for v in op], [0.5] + [cal_p[v][1] for v in op[1:]], sd_p, 184, 400, n_emp=20,
        rhos=[0.0] + [cal_p[v][2] for v in op[1:]], avg=0)
    # weekday: the exchange (posts every grid point, 0.5 bp) against one token book (posts at 0.9, Roll 6 bp)
    run("Wk", [1.0, 0.9], [0.5, 6], 6, 78, 600, grid="5min")
    (RES / "mc_numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")


if __name__ == "__main__":
    main()
