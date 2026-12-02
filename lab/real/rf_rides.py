"""exp34, our own rides: random forest against boosted trees for the ride speed model. Each ride is tested with models that never saw it. Scores distance over 30 s and 60 s from a known speed, using 89 features + 500 Hz vibration bands, the base of the phone's model without forward acceleration or the CNN. usage: python3 rf_rides.py DATA.pkl OUT.csv"""
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent)]
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB, RandomForestRegressor as RF

import config
from idr.models import load_models

R = pickle.load(open(sys.argv[1], "rb"))
cols = load_models(config.OUT / "trees_final.pkl").columns
for r in R:
    r["Z"] = np.c_[r["F"][:, [r["columns"].index(c) for c in cols]], r["H"]].astype(np.float32)
    r["Z"][np.isinf(r["Z"])] = np.nan


def stretches(v, n):
    e = np.flatnonzero(np.diff(np.r_[0, np.isfinite(v).astype(int), 0]))
    return [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a >= n]


def pairs(rs, seed=0):
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for r in rs:
        Z, v = r["Z"], r["v"]
        for s, e in stretches(v, 8):
            for a in range(s, e - 2, 2):
                ts = np.arange(a + 1, min(a + 61, e))
                if len(ts) > 8:
                    ts = np.sort(rng.choice(ts, 8, replace=False))
                Xs.append(np.c_[Z[ts], Z[ts] - Z[a], np.full(len(ts), v[a]), ts - a])
                ys.append(v[ts] - v[a])
    return np.vstack(Xs).astype(np.float32), np.concatenate(ys)


ARMS = {
    "boosted trees": lambda: HGB(max_iter=150, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=2.0, random_state=0),
    "forest leaf 5": lambda: RF(n_estimators=300, min_samples_leaf=5, max_features=0.33, n_jobs=-1, random_state=0),
    "forest leaf 20": lambda: RF(n_estimators=300, min_samples_leaf=20, max_features=0.33, n_jobs=-1, random_state=0),
}
rows = []
for k, r in enumerate(R):
    A, y = pairs([q for j, q in enumerate(R) if j != k])
    for name, make in ARMS.items():
        t0 = time.time()
        m = make().fit(A, y)
        size = len(pickle.dumps(m)) / 1e6
        Z, v = r["Z"], r["v"]
        for L in (30, 60):
            for s, e in stretches(v, L + 1):
                for a in range(s, e - L, 5):
                    if v[a] <= 2:
                        continue
                    t = np.arange(a + 1, a + 1 + L)
                    p = np.clip(v[a] + m.predict(np.c_[Z[t], Z[t] - Z[a], np.full(L, v[a]), t - a].astype(np.float32)), 0, None)
                    rows.append(dict(arm=name, ride=r["name"][-8:], L=L, err=abs(p.sum() - v[t].sum()), dist=v[t].sum(), speed=np.abs(p - v[t]).mean() * 3.6, size=size, secs=time.time() - t0))
    print("done", r["name"][-8:], flush=True)
D = pd.DataFrame(rows)
D.to_csv(sys.argv[2], index=False)
pd.set_option("display.width", 160)
g = D.groupby(["arm", "L"])
print(pd.DataFrame(dict(windows=g.size(), distance_pct=(100 * g.err.sum() / g.dist.sum()).round(1), median_err_m=g.err.median().round(1), speed_kmh=g.speed.mean().round(2), size_mb=g["size"].mean().round(2))).to_string())
w = D[D.L == 30].groupby(["ride", "arm"]).apply(lambda q: 100 * q.err.sum() / q.dist.sum(), include_groups=False).unstack().round(1)
print(w.to_string())
print("rides where the forest beats boosted trees at 30 s:", {a: int((w[a] < w["boosted trees"]).sum()) for a in w.columns if a != "boosted trees"}, "of", len(w))
