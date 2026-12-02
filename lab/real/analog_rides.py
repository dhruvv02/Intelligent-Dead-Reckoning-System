"""exp68, our rides, speed alone: v17's gated analog on top of the ride (one-vehicle) speed model.
Each ride is tested with a ride model trained on the other rides (89 features + 500 Hz bands, as rf_rides.py). At each test start, the analog
uses this ride's own GPS from the last 900 s (past only): features of the moments most like now give an analog speed, blended by agreement.
Distance error over 30 and 60 s from a known speed. usage: python3 analog_rides.py DATA.pkl"""
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent)]
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

import config
from idr.models import load_models

R = pickle.load(open(sys.argv[1], "rb"))
cols = load_models(config.OUT / "trees_final.pkl").columns
for r in R:
    r["Z"] = np.c_[r["F"][:, [r["columns"].index(c) for c in cols]], r["H"]].astype(np.float32)
    r["Z"][np.isinf(r["Z"])] = np.nan
    r["X89"] = r["Z"][:, :len(cols)]


def stretches(v, n):
    e = np.flatnonzero(np.diff(np.r_[0, np.isfinite(v).astype(int), 0]))
    return [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a >= n]


def pairs(rs, rng):
    Xs, ys = [], []
    for r in rs:
        Z, v = r["Z"], r["v"]
        for s, e in stretches(v, 8):
            for a in range(s, e - 2, 2):
                ts = np.arange(a + 1, min(a + 61, e))
                if len(ts) > 8:
                    ts = np.sort(rng.choice(ts, 8, replace=False))
                Xs.append(np.c_[Z[ts], Z[ts] - Z[a], np.full(len(ts), v[a]), ts - a]); ys.append(v[ts] - v[a])
    return np.vstack(Xs).astype(np.float32), np.concatenate(ys)


def analog(r, s, t, feats, tau=0.05, s0=1.0, w_max=0.6, history=900, step=5):
    v = r["v"]
    a = np.arange(s, max(s - history, 0) - 1, -step)
    a = a[np.isfinite(v[a])]
    if len(a) < 20:
        return None
    F = r[feats]
    sd = np.nanstd(F[max(s - 1800, 0):s + 1], 0) + 1e-6
    Fa, Ft = np.nan_to_num(F[a] / sd), np.nan_to_num(F[t] / sd)
    D = ((Ft[None] - Fa[:, None]) ** 2).mean(2)
    Dn = D / (np.median(D, 0, keepdims=True) + 1e-9)
    W = np.exp(-(Dn - Dn.min(0, keepdims=True)) / tau); W /= W.sum(0, keepdims=True)
    g = v[a][:, None]
    an = (W * g).sum(0)
    spread = np.sqrt((W * (g - an) ** 2).sum(0))
    return an, w_max * np.exp(-spread / s0)


rows = []
for k, r in enumerate(R):
    A, y = pairs([q for j, q in enumerate(R) if j != k], np.random.default_rng(0))
    m = HGB(max_iter=150, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=2.0, random_state=0).fit(A, y)
    Z, v = r["Z"], r["v"]
    for L in (30, 60):
        for s, e in stretches(v, L + 1):
            for a0 in range(s, e - L, 5):
                if v[a0] <= 2 or a0 < 120:
                    continue
                t = np.arange(a0 + 1, a0 + 1 + L)
                base = np.clip(v[a0] + m.predict(np.c_[Z[t], Z[t] - Z[a0], np.full(L, v[a0]), t - a0]), 0, None)
                est = {"ride model": base}
                for feats in ("X89", "Z"):
                    got = analog(r, a0, t, feats)
                    if got is not None:
                        an, w = got
                        est[f"ride model + analog ({'89 features' if feats == 'X89' else '89 + 500 Hz bands'})"] = (1 - w) * base + w * an
                        est[f"analog alone ({feats})"] = an
                for arm, p in est.items():
                    rows.append(dict(ride=r["name"][-8:], L=L, arm=arm, err=abs(p.sum() - v[t].sum()), dist=v[t].sum()))
D = pd.DataFrame(rows)
keep = D.groupby(["ride", "L"]).arm.transform("nunique") == D.arm.nunique()
D = D[keep]
pd.set_option("display.width", 200)
print(D.groupby(["arm", "L"]).apply(lambda q: pd.Series({"distance %": 100 * q.err.sum() / q.dist.sum(), "windows": len(q)}), include_groups=False).unstack("L").round(2).to_string())
print(D[D.L == 30].groupby(["ride", "arm"]).apply(lambda q: 100 * q.err.sum() / q.dist.sum(), include_groups=False).unstack().round(1).to_string())
