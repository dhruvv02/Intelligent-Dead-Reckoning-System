"""What can read speed on these rides? Each ride is tested with models that never saw it. Scores absolute speed, and the anchored problem that matters: distance driven in 30 s from a known starting speed. usage: python3 speed_lab.py DATA.pkl"""
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent)]
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

import config
from idr.models import load_models

R = pickle.load(open(sys.argv[1], "rb"))
base = load_models(config.OUT / "trees_final.pkl")
cols = base.columns
rng = np.random.default_rng(0)
for r in R:
    idx = [r["columns"].index(c) for c in cols]
    r["X"] = r["F"][:, idx]


def stretches(v, min_s):
    ok = np.isfinite(v)
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_s]


def anchored_rows(F, a, t, v0):
    return np.c_[F[t], F[t] - F[a], np.full(len(t), v0), t - a]


def windows(r, length=30, step=5):
    return [a for s, e in stretches(r["v"], length + 1) for a in range(s, e - length, step) if r["v"][a] > 2]


def pairs(rs, use_high, n_each=4000):
    Xs, ys = [], []
    for r in rs:
        Z = np.c_[r["X"], r["H"]] if use_high else r["X"]
        v = r["v"]
        for s, e in stretches(v, 8):
            for a in range(s, e - 2, 2):
                ts = np.arange(a + 1, min(a + 41, e))
                if len(ts) > 8:
                    ts = np.sort(rng.choice(ts, 8, replace=False))
                Xs.append(np.c_[Z[ts], Z[ts] - Z[a], np.full(len(ts), v[a]), ts - a])
                ys.append(v[ts] - v[a])
    return np.nan_to_num(np.vstack(Xs).astype(np.float32), nan=np.nan), np.concatenate(ys)


def model():
    return HGB(max_iter=150, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=2.0, random_state=0)


def score(r, predict, length=30):
    """Distance error over `length` s from a known speed, and speed error."""
    errs, dist, se, bias = [], [], [], []
    v = r["v"]
    for a in windows(r, length):
        t = np.arange(a + 1, a + 1 + length)
        p = predict(r, a, t)
        errs.append(np.abs(p - v[t]).sum() * 0 + abs(p.sum() - v[t].sum()))
        dist.append(v[t].sum())
        se.append(np.abs(p - v[t]).mean())
        bias.append((p - v[t]).mean())
    return np.array(errs), np.array(dist), np.array(se), np.array(bias)


def existing(r, a, t):
    return np.clip(r["v"][a] + base.anchored.predict(anchored_rows(r["X"], a, t, r["v"][a])), 0, None)


def hold(r, a, t):
    return np.full(len(t), r["v"][a])


results = {"hold last speed": hold, "car trees, as on the phone": existing}
table = {k: [] for k in ("hold last speed", "car trees, as on the phone", "ride-trained 89", "ride-trained 89 + 500 Hz")}
for k, r in enumerate(R):
    others = [q for j, q in enumerate(R) if j != k]
    A, y = pairs(others, False)
    m89 = model().fit(A, y)
    A, y = pairs(others, True)
    mH = model().fit(A, y)
    def t89(r, a, t, m=m89):
        return np.clip(r["v"][a] + m.predict(anchored_rows(r["X"], a, t, r["v"][a])), 0, None)
    def tH(r, a, t, m=mH):
        Z = np.c_[r["X"], r["H"]]
        return np.clip(r["v"][a] + m.predict(anchored_rows(Z, a, t, r["v"][a])), 0, None)
    for name, f in (("hold last speed", hold), ("car trees, as on the phone", existing), ("ride-trained 89", t89), ("ride-trained 89 + 500 Hz", tH)):
        table[name].append((r["name"][-8:], *score(r, f)))
print(f"{'Tested on rides it never saw':32s} windows  distance error %  speed MAE km/h  bias km/h")
for name, rows in table.items():
    e = np.concatenate([x[1] for x in rows]); d = np.concatenate([x[2] for x in rows]); s = np.concatenate([x[3] for x in rows]); b = np.concatenate([x[4] for x in rows])
    print(f"{name:32s} {len(e):6d}  {100 * e.sum() / d.sum():12.1f}  {s.mean() * 3.6:14.1f}  {b.mean() * 3.6:9.1f}")
print("By ride, distance error %:")
print(pd.DataFrame({name: {x[0]: 100 * x[1].sum() / max(x[2].sum(), 1) for x in rows} for name, rows in table.items()}).round(1).to_string())
