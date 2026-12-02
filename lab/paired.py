"""Paired comparison of full-system runs on the same outages (same drives, starts, lengths, GPS mode).
Change in total error/distance and in median, with 95% intervals bootstrapped by drive. usage: python3 lab/paired.py BASE.csv OTHER.csv [...]"""
import sys

import numpy as np
import pandas as pd

K = ["drive", "start", "tunnel_s", "mode"]


def load(p):
    d = pd.read_csv(p)
    if "mode" not in d:
        d["mode"] = "phone"
    return d[d.method == "6 FULL+map"].set_index(K)[["error_m", "distance_m", "drift_pct"]]


base = load(sys.argv[1])
rng = np.random.default_rng(0)
for other in sys.argv[2:]:
    o = load(other)
    j = base.join(o, rsuffix="_o", how="inner").reset_index()
    drives = j.drive.unique()
    for L in (30, 60, 120, "all"):
        q = j if L == "all" else j[j.tunnel_s == L]
        tot = lambda x, c: 100 * x[c].sum() / x.distance_m.sum()
        d_tot = tot(q, "error_m_o") - tot(q, "error_m")
        d_med = q.drift_pct_o.median() - q.drift_pct.median()
        boots = []
        for _ in range(2000):
            pick = rng.choice(drives, len(drives))
            b = pd.concat([q[q.drive == x] for x in pick])
            boots.append(tot(b, "error_m_o") - tot(b, "error_m"))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        better = (q.error_m_o < q.error_m - 1).mean() * 100
        worse = (q.error_m_o > q.error_m + 1).mean() * 100
        print(f"{other.split('/')[-1]:38s} {str(L):>4s}  total {tot(q, 'error_m'):5.2f} -> {tot(q, 'error_m_o'):5.2f} ({d_tot:+.2f}, 95% {lo:+.2f} to {hi:+.2f})  median {d_med:+.2f}  better {better:4.1f}% worse {worse:4.1f}%  p95 {q.error_m.quantile(.95):.0f}->{q.error_m_o.quantile(.95):.0f} m")
