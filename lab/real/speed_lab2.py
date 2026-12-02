"""Variants of the vibration speed model, each ride tested with models that never saw it. usage: python3 speed_lab2.py DATA.pkl"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent), str(HERE)]
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

import config
from idr.models import load_models
import vibration

R = pickle.load(open(sys.argv[1], "rb"))
base = load_models(config.OUT / "trees_final.pkl")
for r in R:
    r["X"] = r["F"][:, [r["columns"].index(c) for c in base.columns]]
NH = len(vibration.NAMES)
VERT_ACROSS, PEAKS, GYRO = list(range(20)), [20, 21, 22, 23], list(range(24, NH))


def stretches(v, n):
    ok = np.isfinite(v)
    e = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    return [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a >= n]


def Z(r, cfg):
    parts = []
    if cfg.get("x", True):
        parts.append(r["X"])
    if cfg.get("h") is not None:
        parts.append(r["H"][:, cfg["h"]])
    return np.hstack(parts)


def train_rows(rs, cfg, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for r in rs:
        z, v = Z(r, cfg), r["v"]
        for s, e in stretches(v, 8):
            for a in range(s, e - 2, 2):
                ts = np.arange(a + 1, min(a + cfg.get("reach", 41), e))
                if len(ts) > 8:
                    ts = np.sort(rng.choice(ts, 8, replace=False))
                X.append(np.c_[z[ts], z[ts] - z[a], np.full(len(ts), v[a]), ts - a])
                y.append(v[ts] - v[a])
    return np.vstack(X).astype(np.float32), np.concatenate(y)


def fit(rs, cfg):
    X, y = train_rows(rs, cfg)
    models = []
    for seed in range(cfg.get("ens", 1)):
        models.append(HGB(max_iter=cfg.get("iters", 150), learning_rate=cfg.get("lr", .06), max_leaf_nodes=cfg.get("leaves", 15), min_samples_leaf=cfg.get("leaf", 30), l2_regularization=2.0, random_state=seed, max_features=cfg.get("mf", 1.0)).fit(X, y))
    return models


def evaluate(a):
    cfg, k = a
    r = R[k]
    ms = fit([q for j, q in enumerate(R) if j != k], cfg)
    z, v = Z(r, cfg), r["v"]
    rows = []
    for L in (15, 30):
        for s, e in stretches(v, L + 1):
            for start in range(s, e - L, 5):
                if v[start] <= 2:
                    continue
                t = np.arange(start + 1, start + 1 + L)
                X = np.c_[z[t], z[t] - z[start], np.full(L, v[start]), t - start].astype(np.float32)
                p = np.clip(v[start] + np.mean([m.predict(X) for m in ms], axis=0), 0, None)
                rows.append((L, abs(p.sum() - v[t].sum()), v[t].sum(), np.abs(p - v[t]).mean(), (p - v[t]).mean()))
    return r["name"][-8:], rows


CONFIGS = {
    "89 + vib + peaks + gyro": dict(h=VERT_ACROSS + PEAKS + GYRO),
    "89 + vib": dict(h=VERT_ACROSS),
    "89 + vib + gyro": dict(h=VERT_ACROSS + GYRO),
    "vib + peaks + gyro only": dict(x=False, h=VERT_ACROSS + PEAKS + GYRO),
    "all, more trees": dict(h=VERT_ACROSS + PEAKS + GYRO, iters=300, lr=.04),
    "all, smaller trees": dict(h=VERT_ACROSS + PEAKS + GYRO, leaves=7, leaf=40, iters=250, lr=.05),
    "all, 3 averaged, random features": dict(h=VERT_ACROSS + PEAKS + GYRO, ens=3, mf=.5),
    "all, reach 60 s": dict(h=VERT_ACROSS + PEAKS + GYRO, reach=61),
}
if __name__ == "__main__":
    print(f"{'Variant':36s} 15 s err%  30 s err%  speed MAE  bias  | 30 s err% by ride")
    with ProcessPoolExecutor(7) as pool:
        for name, cfg in CONFIGS.items():
            res = list(pool.map(evaluate, [(cfg, k) for k in range(len(R))]))
            rows = [x for _, rs in res for x in rs]
            d = pd.DataFrame(rows, columns=["L", "e", "d", "s", "b"])
            q = lambda L: 100 * d[d.L == L].e.sum() / d[d.L == L].d.sum()
            by = [100 * sum(x[1] for x in rs if x[0] == 30) / max(sum(x[2] for x in rs if x[0] == 30), 1) for _, rs in res]
            print(f"{name:36s} {q(15):8.1f}  {q(30):8.1f}  {d[d.L == 30].s.mean() * 3.6:8.1f}  {d[d.L == 30].b.mean() * 3.6:5.1f}  | " + " ".join(f"{b:5.1f}" for b in by), flush=True)
