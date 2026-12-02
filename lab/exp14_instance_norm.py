"""Experiment 14, speed only. Instance normalisation for domain shift (the RevIN idea, for trees): describe each feature relative to this phone's own last
10 minutes, using statistics known at the outage start. Same trees, same training. Tested on sets training never saw, including Hong Kong and Bangladesh."""
import glob
import os
os.environ.setdefault("OMP_NUM_THREADS", "8")

import common
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import test_context_trees as tc

C = common.T7
A_MAX = 120


def add_stats(p):
    F = pd.DataFrame(p["F"])
    r = F.rolling(600, min_periods=60)
    p["m"], p["s"] = r.mean().values.astype(np.float32), (r.std().values + 1e-3).astype(np.float32)
    return p


def rows(p, t, a, mode):
    F, v = p["F"], p["v"]
    base = [v[a][:, None], (t - a)[:, None]]
    if mode == "plain":
        return np.hstack([F[t], F[t] - F[a]] + base).astype(np.float32)
    z_t, z_d = (F[t] - p["m"][a]) / p["s"][a], (F[t] - F[a]) / p["s"][a]
    if mode == "norm":
        return np.hstack([z_t, z_d] + base).astype(np.float32)
    return np.hstack([F[t], F[t] - F[a], z_t, z_d] + base).astype(np.float32)     # both


def fit(train, mode, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for p in train:
        t = np.arange(A_MAX + 70, len(p["v"]))
        if not len(t):
            continue
        a = t - rng.integers(1, A_MAX + 1, len(t))
        ok = np.isfinite(p["v"][t]) & np.isfinite(p["v"][a])
        X.append(rows(p, t[ok], a[ok], mode))
        y.append(p["v"][t[ok]] - p["v"][a[ok]])
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed).fit(np.vstack(X), np.concatenate(y))


def evaluate(models, tests, n_out=15):
    out = []
    for p in tests:
        v = p["v"]
        last = len(v) - A_MAX - 1
        if last <= 70:
            continue
        rng = np.random.default_rng(sum(map(ord, p["name"])))
        good = pd.Series(np.isfinite(v)).rolling(A_MAX + 1).min().shift(-A_MAX).fillna(0).values[:last] > 0
        cand = np.where(good & (v[:last] > 3) & (np.arange(last) >= 70))[0]
        for s in (rng.choice(cand, min(n_out, len(cand)), replace=False) if len(cand) else []):
            s = int(s)
            t = np.arange(s + 1, s + A_MAX + 1)
            a = np.full(len(t), s)
            for label, (m, mode) in models.items():
                g = np.clip(v[s] + m.predict(rows(p, t, a, mode)), 0, None)
                for L in (30, 60, 120):
                    out.append(dict(group=p["group"], name=p["name"], method=label, s=s, L=L, v0=v[s], dist=v[t[:L]].sum(), signed=g[:L].sum() - v[t[:L]].sum()))
    return out


def extra():
    out = []
    d = pd.read_pickle(f"{C}/urbannav/deep_drive/HK__DeepUrban__1__Xiaomi8.pkl")
    out.append(tc.piece(d, "Hong Kong", "hk"))
    for p in sorted(glob.glob(f"{C}/stride_drives/[!.]*.pkl")):
        out.append(tc.piece(pd.read_pickle(p), "STRIDE", os.path.basename(p)))
    for p in sorted(glob.glob(f"{C}/roadsens_drives/[!.]*.pkl")):
        out.append(tc.piece(pd.read_pickle(p), "RoadSens", os.path.basename(p)))
    return out


data = [add_stats(p) for p in tc.load() + extra()]
print(len(data), "pieces", flush=True)
R = []
for car in ("VW_Golf", "VW_Passat"):
    other = "VW_Passat" if car == "VW_Golf" else "VW_Golf"
    train = [p for p in data if p["group"] in ("IO train", "comma car 1") or (p["group"] == other and p["name"].split("__")[3] in tc.TRAIN_PHONES)]
    models = {m: (fit(train, m), m) for m in ("plain", "norm", "both")}
    print("trained without", car, flush=True)
    tests = [p for p in data if p["group"] == car]
    if car == "VW_Golf":
        tests += [p for p in data if p["group"] in ("IO val", "comma car 2", "Hong Kong", "STRIDE", "RoadSens")]
    R += evaluate(models, tests)
r = pd.DataFrame(R)
r = r[r.dist > 20]
r["err"], r["pct"] = r.signed.abs(), 100 * r.signed.abs() / r.dist
r.to_csv(f"{common.HERE}/out/exp14.csv", index=False)
pd.set_option("display.width", 170)
t = lambda q: pd.Series(dict(n=len(q), median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean(), ratio=1 + q.signed.sum() / q.dist.sum()))
print(r[r.L == 60].groupby(["group", "method"], sort=False).apply(t, include_groups=False).round(2).to_string())
print(r.groupby(["method", "L"], sort=False).apply(t, include_groups=False).round(2).unstack("L").drop(columns="n", level=0).to_string())
r["band"] = pd.cut(r.v0, [0, 8, 15, 25, 60])
print(r[r.L == 60].groupby(["band", "method"], observed=True).apply(t, include_groups=False).round(2).to_string())
