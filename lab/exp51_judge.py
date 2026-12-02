"""exp51: train the map-trust judge on some development sets and test it on the held-out one.
Input: out/sixphone_nav_x51_*.csv (rows from exp51_selector). Each held-out set is scored by total error / distance for: always the map,
never the map, the judge (map unless it predicts the no-map estimate is better), a cautious judge (switch only when confident), and a perfect chooser.
usage: python3 lab/exp51_judge.py"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGC

HERE = os.path.dirname(os.path.abspath(__file__))
FEATURES = ["tunnel_s", "gap_m", "gap_rel", "est_dist", "fit_last10", "fit_min", "fit_mean", "spread_end", "spread_max", "spread_rel", "restarts", "turned"]

D = []
for f in sorted(glob.glob(os.path.join(HERE, "..", "out", "sixphone_nav_x51_*.csv"))):
    d = pd.read_csv(f)
    d = d[d.method == "sel_log"].copy()
    d["set"] = os.path.basename(f)[len("sixphone_nav_x51_"):-4]
    D.append(d)
D = pd.concat(D, ignore_index=True)
D["gap_rel"] = D.gap_m / D.est_dist.clip(lower=20)
D["spread_rel"] = D.spread_end / D.est_dist.clip(lower=20)
D["full_better"] = (D.err_full < D.err_map - 5).astype(int)          # worth switching only if clearly better
print("rows per set", D.groupby("set").size().to_dict())
tot = lambda q, e: 100 * q[e].sum() / q.distance_m.sum()
rows = []
for held in sorted(D.set.unique()):
    tr, te = D[D.set != held], D[D.set == held].copy()
    m = HGC(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=0).fit(tr[FEATURES], tr.full_better)
    p = m.predict_proba(te[FEATURES])[:, 1]
    for thr in (0.5, 0.7):
        te[f"judge_{thr}"] = np.where(p > thr, te.err_full, te.err_map)
    te["oracle"] = np.minimum(te.err_full, te.err_map)
    for L in (30, 60, 120, "all"):
        q = te if L == "all" else te[te.tunnel_s == L]
        rows.append(dict(held_out=held, L=L, n=len(q), map=tot(q, "err_map"), no_map=tot(q, "err_full"), judge=tot(q, "judge_0.5"), cautious=tot(q, "judge_0.7"), oracle=tot(q, "oracle"), switched=100 * (p[q.index - te.index[0]] > 0.5).mean() if False else np.nan))
R = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(R.drop(columns="switched").round(2).to_string(index=False))
A = R[R.L == "all"]
print("\nmean over held-out sets (all lengths):", A[["map", "no_map", "judge", "cautious", "oracle"]].mean().round(2).to_dict())
