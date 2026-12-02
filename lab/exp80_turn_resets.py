"""exp80: do junction turns already reset the along-road error in the map filter? (the owner's "fixed points" idea, turns only)
For each v17 outage (method 6 FULL+map, IO-VNBD validation), from the true track: where the last big turn (heading change over TURN_DEG within
15 s, speed over 2 m/s) ends, and the distance driven after it. If turns reset the error, outages whose last turn came late (little distance
after it) should end with much smaller errors than outages of the same length with an early turn or none.
usage: python3 lab/exp80_turn_resets.py RESULTS.csv"""
import sys

import common  # noqa: F401  (paths)
import numpy as np
import pandas as pd

import config
import idr_all_in_one_new as I

TURN_DEG, WIN_S = 60, 15
R = pd.read_csv(sys.argv[1])
R = R[R.method == "6 FULL+map"]
D = pd.read_pickle(config.DRIVES_FILE)
rows = []
for name, g in R.groupby("drive"):
    d = D[name]
    hz = I.HZ
    h = np.unwrap(np.radians(d.true_heading.values[::hz]))     # per second
    v = d.true_speed.values[::hz]
    for _, r in g.iterrows():
        a = int(r.start) // hz
        b = a + int(r.tunnel_s)
        if b + 1 >= len(h):
            continue
        last_turn_end = None
        for t in range(a + WIN_S, b + 1):
            if abs(np.degrees(h[t] - h[t - WIN_S])) > TURN_DEG and v[t - WIN_S:t].mean() > 2:
                last_turn_end = t
        dist = v[a:b].sum()
        after = v[last_turn_end:b].sum() if last_turn_end is not None else dist
        rows.append(dict(drive=name, L=int(r.tunnel_s), mode=r["mode"], err=r.error_m, dist=dist, after_turn=after, turned=last_turn_end is not None))
X = pd.DataFrame(rows)
X["share_after"] = X.after_turn / X.dist.clip(lower=1)
pd.set_option("display.width", 200)
for L in (60, 120):
    q = X[X.L == L]
    grp = pd.cut(q.share_after, [-0.01, 0.33, 0.67, 0.999, 1.01], labels=["turn in the last third", "turn in the middle", "turn in the first third", "no big turn"])
    print(f"--- {L} s outages: error by where the last big turn was (n={len(q)})")
    print(q.groupby(grp, observed=True).apply(lambda z: pd.Series(dict(n=len(z), total_pct=100 * z.err.sum() / z.dist.sum(), median_m=z.err.median(), mean_dist_m=z.dist.mean(), mean_after_m=z.after_turn.mean())), include_groups=False).round(1).to_string())
    c_total, c_after = np.corrcoef(q.err, q.dist)[0, 1], np.corrcoef(q.err, q.after_turn)[0, 1]
    print(f"correlation of error with whole distance {c_total:.2f}, with distance since the last turn {c_after:.2f}")
