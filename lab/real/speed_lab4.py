"""New speed ideas, each ride tested with models that never saw it, all usual-mount rides. usage: python3 speed_lab4.py DATA.pkl
base: the 0.7 model. push: adds forward acceleration added up since the anchor (hard acceleration and braking). absolute: blends in a model of speed itself. stops: a vehicle stop classifier. ensemble: 5 averaged."""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent), str(HERE)]
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGC
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

import config
from idr.models import load_models
from train_vehicle import stretches, usual_mount

R = [r for r in pickle.load(open(sys.argv[1], "rb")) if usual_mount(r)]
columns = load_models(config.OUT / "trees_final.pkl").columns
for r in R:
    r["z"] = np.c_[r["F"][:, [r["columns"].index(c) for c in columns]], r["H"]].astype(np.float32)
    a = r["acc10"].astype(float)
    g = pd.DataFrame(a).rolling(600, min_periods=50).mean().bfill().values   # slow gravity, in the phone's axes
    r["lin"] = a - g


def forward_axis(rides):
    """Which way forward is in the phone's axes, from GPS speed changes: same mount, so one axis fits all these rides."""
    X, y = [], []
    for r in rides:
        n = min(len(r["v"]), len(r["lin"]) // 10)
        lin = np.array([r["lin"][s * 10 - 20:s * 10 + 20].mean(0) if s >= 2 and s * 10 + 20 <= len(r["lin"]) else [np.nan] * 3 for s in range(n)])
        dv = (np.r_[r["v"][2:], [np.nan, np.nan]] - np.r_[[np.nan, np.nan], r["v"][:-2]]) / 4
        dv = dv[:n]
        ok = np.isfinite(dv) & np.isfinite(lin).all(1)
        X.append(lin[ok]); y.append(dv[ok])
    X, y = np.vstack(X), np.concatenate(y)
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    return w, float(np.corrcoef(X @ w, y)[0, 1])


def push_series(r, w):
    """Forward acceleration added up, per second. A change between two seconds estimates the speed change, from physics."""
    c = np.cumsum(np.nan_to_num(r["lin"] @ w)) / 10
    n = len(r["z"])
    return c[np.minimum(np.arange(n) * 10, len(c) - 1)].astype(np.float32)


def rows(r, a0, t, cfg, c):
    z = r["z"]
    base = [z[t], z[t] - z[a0], np.full(len(t), r["v"][a0]), t - a0]
    if cfg.get("push"):
        base.append(c[t] - c[a0])
    return np.c_[tuple(base)].astype(np.float32)


def train_rows(rs, cfg, w):
    rng = np.random.default_rng(0)
    X, y = [], []
    for r in rs:
        c = push_series(r, w) if w is not None else None
        v = r["v"]
        for s, e in stretches(v, 8):
            for a0 in range(s, e - 2, 2):
                ts = np.arange(a0 + 1, min(a0 + 41, e))
                if len(ts) > 8:
                    ts = np.sort(rng.choice(ts, 8, replace=False))
                X.append(rows(r, a0, ts, cfg, c))
                y.append(v[ts] - v[a0])
    return np.vstack(X), np.concatenate(y)


def job(a):
    name, cfg, k = a
    r = R[k]
    pool = [q for q in R if q is not r]
    w = forward_axis(pool)[0] if cfg.get("push") else None
    X, y = train_rows(pool, cfg, w)
    ms = [HGB(max_iter=cfg.get("iters", 250), learning_rate=.05, max_leaf_nodes=cfg.get("leaves", 7), min_samples_leaf=40, l2_regularization=2.0, random_state=s, max_features=cfg.get("mf", 1.0)).fit(X, y) for s in range(cfg.get("ens", 1))]
    ab, st = None, None
    if cfg.get("absolute") or cfg.get("stops"):
        Z = np.vstack([q["z"][np.isfinite(q["v"])] for q in pool])
        V = np.concatenate([q["v"][np.isfinite(q["v"])] for q in pool])
        if cfg.get("absolute"):
            ab = HGB(max_iter=200, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=2.0, random_state=0).fit(Z, V)
        if cfg.get("stops"):
            st = HGC(max_iter=120, learning_rate=.06, max_leaf_nodes=7, min_samples_leaf=15, random_state=0, class_weight="balanced").fit(Z, V < 1.0)
    c = push_series(r, w) if w is not None else None
    v, out = r["v"], []
    for L in (15, 30):
        for s, e in stretches(v, L + 1):
            for a0 in range(s, e - L, 5):
                if v[a0] <= 2:
                    continue
                t = np.arange(a0 + 1, a0 + 1 + L)
                p = np.clip(v[a0] + np.mean([m.predict(rows(r, a0, t, cfg, c)) for m in ms], axis=0), 0, None)
                if ab is not None:
                    both = ab.predict(r["z"][np.r_[a0, t]])
                    p = np.clip((1 - cfg["absolute"]) * p + cfg["absolute"] * (v[a0] + both[1:] - both[0]), 0, None)
                if st is not None:
                    p = np.where(st.predict_proba(r["z"][t])[:, 1] > cfg["stops"], 0.0, p)
                m = v[t].mean()
                out.append((L, abs(p.sum() - v[t].sum()), v[t].sum(), np.abs(p - v[t]).mean(), np.abs(p - v[t])[np.abs(np.gradient(v[t])) > 1.0].sum(), (np.abs(np.gradient(v[t])) > 1.0).sum()))
    return name, r["name"][-8:], out


CONFIGS = {
    "base (0.7 model)": {},
    "+ forward acceleration": dict(push=True),
    "+ absolute 30%": dict(absolute=.3),
    "+ absolute 50%": dict(absolute=.5),
    "+ vehicle stop classifier": dict(stops=.7),
    "5 averaged": dict(ens=5, mf=.6),
    "forward + 5 averaged": dict(push=True, ens=5, mf=.6),
    "forward + absolute 30% + 5 averaged": dict(push=True, ens=5, mf=.6, absolute=.3),
}
if __name__ == "__main__":
    print("forward axis on all rides, correlation with GPS speed change:", [round(x, 3) if isinstance(x, float) else np.round(x, 3).tolist() for x in forward_axis(R)])
    print(f"{'Idea':38s} 15 s err%  30 s err%  speed MAE  in accel/brake km/h | 30 s by ride")
    with ProcessPoolExecutor(7) as pool:
        for name, cfg in CONFIGS.items():
            res = list(pool.map(job, [(name, cfg, k) for k in range(len(R))]))
            d = pd.DataFrame([x for _, _, o in res for x in o], columns=["L", "e", "d", "s", "ha", "hn"])
            q = lambda L: 100 * d[d.L == L].e.sum() / d[d.L == L].d.sum()
            x = d[d.L == 30]
            by = [100 * sum(y[1] for y in o if y[0] == 30) / max(sum(y[2] for y in o if y[0] == 30), 1) for _, _, o in res]
            print(f"{name:38s} {q(15):8.1f}  {q(30):8.1f}  {x.s.mean() * 3.6:8.1f}  {x.ha.sum() / max(x.hn.sum(), 1) * 3.6:18.1f} | " + " ".join(f"{b:5.1f}" for b in by), flush=True)
