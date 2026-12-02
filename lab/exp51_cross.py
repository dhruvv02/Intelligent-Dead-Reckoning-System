"""exp51 cross-dataset check: judge trained on all comma chunks 2-5 and the six-phone sample, tested on IO-VNBD validation (another country,
10 Hz data, never seen by the judge). Also the reverse direction is not possible yet. usage: python3 lab/exp51_cross.py"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGC

HERE = os.path.dirname(os.path.abspath(__file__))
F = ["tunnel_s", "gap_m", "gap_rel", "est_dist", "fit_last10", "fit_min", "fit_mean", "spread_end", "spread_max", "spread_rel", "restarts", "turned"]


def prep(d):
    d = d[d.method == "sel_log"].copy()
    d["gap_rel"] = d.gap_m / d.est_dist.clip(lower=20)
    d["spread_rel"] = d.spread_end / d.est_dist.clip(lower=20)
    d["full_better"] = (d.err_full < d.err_map - 5).astype(int)
    return d


tr = prep(pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, "..", "out", "sixphone_nav_x51_*.csv")))]))
te = prep(pd.read_csv(os.path.join(HERE, "out", "exp36_full_hgb_s1.0_e0.0_sel.csv")))
m = HGC(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=0).fit(tr[F], tr.full_better)
p = m.predict_proba(te[F])[:, 1]
tot = lambda q, e: 100 * q[e].sum() / q.distance_m.sum()
for thr in (0.5, 0.6, 0.7):
    te[f"j{thr}"] = np.where(p > thr, te.err_full, te.err_map)
te["oracle"] = np.minimum(te.err_full, te.err_map)
rng = np.random.default_rng(0)
for L in (30, 60, 120, "all"):
    q = te if L == "all" else te[te.tunnel_s == L]
    boots = []
    drives = q.drive.unique()
    for _ in range(2000):
        b = pd.concat([q[q.drive == x] for x in rng.choice(drives, len(drives))])
        boots.append(tot(b, "j0.5") - tot(b, "err_map"))
    print(f"{str(L):>4s} n={len(q):4d} map {tot(q, 'err_map'):5.2f}  no map {tot(q, 'err_full'):5.2f}  judge 0.5 {tot(q, 'j0.5'):5.2f} (change {tot(q, 'j0.5') - tot(q, 'err_map'):+.2f}, 95% {np.percentile(boots, 2.5):+.2f} to {np.percentile(boots, 97.5):+.2f})  0.6 {tot(q, 'j0.6'):5.2f}  0.7 {tot(q, 'j0.7'):5.2f}  oracle {tot(q, 'oracle'):5.2f}  switched {100 * (p[q.index - te.index.min()] > 0.5).mean() if False else 0:.0f}")
print("share switched to no-map:", round(100 * (p > 0.5).mean(), 1), "%; by mode:", te.assign(sw=p > 0.5).groupby("mode").sw.mean().round(3).to_dict())
imp = pd.Series(np.abs(np.corrcoef(np.c_[tr[F].fillna(0).values, tr.full_better.values].T)[-1, :-1]), index=F).sort_values(ascending=False)
print("feature correlation with 'no-map better':", imp.round(2).to_dict())
