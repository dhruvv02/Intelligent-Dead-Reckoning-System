"""exp40, speed alone: forward acceleration as tree inputs, with the forward axis found from the IMU only.
When the car turns, its sideways acceleration is speed x yaw rate, so the horizontal direction that moves with yaw rate is "left";
forward = left x up. Everything uses past samples only, and no GPS, so it is legal inside an outage.
New inputs per second: a leaky running sum of forward acceleration (tau 60 s, slow mean removed) and its 5 s mean.
F[t] - F[anchor] of the running sum is then about the speed change since the anchor. The trees learn how far to trust it.
Train: IO-VNBD training drives + six-phone raw drives (3 phones), with and without the new inputs.
Score: IO-VNBD validation and comma chunks 3-4 (development, never in training), distance error over 30/60/120 s from a known speed.
usage: python3 lab/exp40_forward.py"""
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import common
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

import config
import idr_all_in_one_new as I

HZ = 10
TAU_S, LAT_WIN_S, SLOW_S = 60, 300, 120


def forward_features(d):
    acc = d[["ax", "ay", "az"]].values.astype(float)
    gyr = d[["gx", "gy", "gz"]].values.astype(float)
    g = pd.DataFrame(acc).rolling(10 * HZ, min_periods=HZ).mean().bfill().values          # past-only gravity
    up = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
    lin = acc - g
    hor = lin - (lin * up).sum(1, keepdims=True) * up
    w = (gyr * up).sum(1)                                                                # yaw rate about "up"
    s = pd.DataFrame(hor * w[:, None]).rolling(LAT_WIN_S * HZ, min_periods=30 * HZ).sum().values
    s = s - (s * up).sum(1, keepdims=True) * up
    n = np.linalg.norm(s, axis=1, keepdims=True)
    left = s / np.maximum(n, 1e-9)
    fwd = np.cross(left, up)
    af = (hor * fwd).sum(1)
    af[~np.isfinite(af) | (n[:, 0] < 1e-3)] = 0.0
    # The sign depends on the phone's gyro convention, so fix it from GPS speed changes in the first 10 minutes (GPS is on then).
    v = pd.Series(d["true_speed"].values.astype(float)).interpolate().bfill().values if "gps_speed" not in d else d["gps_speed"].values.astype(float)
    dv = pd.Series(np.gradient(v) * HZ).rolling(2 * HZ, center=True, min_periods=1).mean().values
    early = slice(0, min(len(af), 600 * HZ))
    sm = pd.Series(af).rolling(2 * HZ, center=True, min_periods=1).mean().values
    if np.nanstd(sm[early]) > 0 and np.nanstd(dv[early]) > 0 and np.corrcoef(sm[early], dv[early])[0, 1] < 0:
        af = -af
    af = af - pd.Series(af).rolling(SLOW_S * HZ, min_periods=HZ).mean().fillna(0).values   # slope and gravity leak
    k = np.exp(-1.0 / (TAU_S * HZ))
    cum = np.empty_like(af)
    c = 0.0
    for i, a in enumerate(af):
        c = c * k + a / HZ
        cum[i] = c
    out = pd.DataFrame({"fwd_cum": cum, "fwd_5s": pd.Series(af).rolling(5 * HZ, min_periods=1).mean().values})
    return out.iloc[::HZ].reset_index(drop=True)


def table(item):
    name, d = item
    f = I.ai_features(d)
    e = forward_features(d).iloc[:len(f)].reset_index(drop=True)
    return name, f.iloc[:len(e)], e, d["true_speed"].values[::HZ][:len(e)]


def build(drives):
    with ProcessPoolExecutor(8) as pool:
        return list(pool.map(table, drives.items()))


def pairs(rows, extra, rng, per=2):
    X, y = [], []
    for name, f, e, v in rows:
        F = np.c_[f.values, e.values] if extra else f.values
        F = F.astype(np.float32)
        if len(F) < I.ANCHOR_MAX_S + 20:
            continue
        t = np.repeat(np.arange(I.ANCHOR_MAX_S + 10, len(F)), per)
        a = t - rng.integers(1, I.ANCHOR_MAX_S + 1, len(t))
        X.append(np.c_[F[t], F[t] - F[a], v[a], t - a]); y.append(v[t] - v[a])
    return np.vstack(X), np.concatenate(y)


def score(model, rows, extra, rng, label):
    out = []
    for name, f, e, v in rows:
        F = (np.c_[f.values, e.values] if extra else f.values).astype(np.float32)
        for L in (30, 60, 120):
            st = np.flatnonzero(v[:len(v) - L - 1] > 3)
            if len(st) == 0:
                continue
            for a in rng.choice(st, min(40, len(st)), replace=False):
                t = a + 1 + np.arange(L)
                p = np.clip(v[a] + model.predict(np.c_[F[t], F[t] - F[a], np.full(L, v[a]), t - a]), 0, None)
                dv = abs(v[t[-1]] - v[a])
                out.append(dict(set=label, L=L, err=abs(p.sum() - v[t].sum()), dist=v[t].sum(), hard=dv > 5))
    return pd.DataFrame(out)


if __name__ == "__main__":
    t0 = time.time()
    io = {k: d for k, d in pd.read_pickle(config.DRIVES_FILE).items() if k not in I.STATIONARY_DRIVES}
    train = {k: d for k, d in io.items() if k not in I.VALIDATION_DRIVES}
    val = {k: d for k, d in io.items() if k in I.VALIDATION_DRIVES and len(d) > 2400}
    six = {os.path.basename(p)[:-4]: pd.read_pickle(p) for p in sorted(glob.glob(f"{config.T7}/drives10hz/[!.]*.pkl")) if os.path.basename(p)[:-4].split("__")[3] in ("iPhone_15_Pro_Max", "Galaxy_S10", "Mi_11")}
    comma = {os.path.basename(p)[:-4]: pd.read_pickle(p) for k in (3, 4) for p in sorted(glob.glob(f"{config.T7}/comma_drives_c{k}/[!.]*.pkl"))}
    for k, d in comma.items():                       # each comma session is its own piece (truth jumps between minutes)
        pass
    comma = {f"{k}__{s}": g.reset_index(drop=True) for k, d in comma.items() for s, g in d.groupby("session") if len(g) > 3000}
    for k, d in six.items():
        six[k] = d[["ax", "ay", "az", "gx", "gy", "gz", "true_speed"]].assign(true_speed=lambda q: q.true_speed.interpolate(limit=30).fillna(0))
    print("drives: train", len(train), "+ six", len(six), "| val", len(val), "| comma dev pieces", len(comma), flush=True)
    R_train = build({**train, **six}); R_val = build(val); R_comma = build(comma)
    print("features built in", round((time.time() - t0) / 60, 1), "min", flush=True)
    res = []
    for extra in (False, True):
        X, y = pairs(R_train, extra, np.random.default_rng(0))
        X[np.isinf(X)] = np.nan
        m = HGB(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=4).fit(X, y)
        for rows, label in ((R_val, "IO-VNBD validation"), (R_comma, "comma dev c3-c4")):
            r = score(m, rows, extra, np.random.default_rng(1), label); r["arm"] = "with forward accel" if extra else "base"; res.append(r)
    D = pd.concat(res); D.to_csv(common.HERE + "/out/exp40_forward.csv", index=False)
    pd.set_option("display.width", 200)
    f = lambda q: pd.Series({"total %": 100 * q.err.sum() / q.dist.sum(), "n": len(q)})
    print(D.groupby(["set", "arm", "L"]).apply(f, include_groups=False).unstack("L").round(2).to_string())
    print("\nhard speed changes only (>5 m/s over the window):")
    print(D[D.hard].groupby(["set", "arm", "L"]).apply(f, include_groups=False).unstack("L").round(2).to_string())
