"""exp52, speed alone: two ideas for speed on unseen vehicles.
trend: the trees also see the last seconds' trend, F[t] - F[t-3] and F[t] - F[t-10] (DVSE reads 10 s sequences; our inputs had only now and
       change since the anchor).
aug:   each training drive is copied twice with its vibration levels rescaled, as another car, phone or mount would give: accelerometer
       magnitudes x g (g log-uniform 0.6-1.6), gyro x h (0.8-1.25), log band powers shifted by 2 log g, ratios and shares unchanged.
Same data and scoring as exp40/43/48 (IO-VNBD validation, comma chunks 3-4 development). usage: python3 lab/exp52_trend_aug.py"""
import glob
import os

import common
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

import config
import idr_all_in_one_new as I
import exp40_forward as X


def augment(f, rng):
    g, h = np.exp(rng.uniform(np.log(0.6), np.log(1.6))), np.exp(rng.uniform(np.log(0.8), np.log(1.25)))
    f = f.copy()
    for c in f.columns:
        if c.startswith(("vert_", "horiz_")) and any(k in c for k in ("_mean_", "_std_", "_peak_", "_hf_")):
            f[c] *= g
        elif c.startswith("rot_") and any(k in c for k in ("_mean_", "_std_", "_peak_", "_hf_")):
            f[c] *= h
        elif "_band_" in c:
            f[c] += 2 * np.log(g if not c.startswith("rot_") else h)
        elif c == "turn_speed_5s":
            f[c] *= g / h
    return f


def matrix(f, trend):
    F = f.values.astype(np.float32)
    if not trend:
        return F
    lag = lambda k: np.r_[np.repeat(F[:1], k, axis=0), F[:-k]]
    return np.c_[F, F - lag(3), F - lag(10)]


def pairs(rows, trend, aug, rng, per=2):
    Xs, ys = [], []
    for name, f, e, v in rows:
        copies = [f] + ([augment(f, rng), augment(f, rng)] if aug else [])
        for c in copies:
            F = matrix(c, trend)
            if len(F) < I.ANCHOR_MAX_S + 20:
                continue
            t = np.repeat(np.arange(I.ANCHOR_MAX_S + 10, len(F)), per)
            a = t - rng.integers(1, I.ANCHOR_MAX_S + 1, len(t))
            Xs.append(np.c_[F[t], F[t] - F[a], v[a], t - a]); ys.append(v[t] - v[a])
    X_, y_ = np.vstack(Xs), np.concatenate(ys)
    X_[np.isinf(X_)] = np.nan
    return X_, y_


def score(model, rows, trend, rng, label):
    out = []
    for name, f, e, v in rows:
        F = matrix(f, trend)
        for L in (30, 60, 120):
            st = np.flatnonzero(v[:len(v) - L - 1] > 3)
            for a in rng.choice(st, min(40, len(st)), replace=False) if len(st) else []:
                t = a + 1 + np.arange(L)
                Z = np.c_[F[t], F[t] - F[a], np.full(L, v[a]), t - a]; Z[np.isinf(Z)] = np.nan
                p = np.clip(v[a] + model.predict(Z), 0, None)
                out.append(dict(set=label, L=L, err=abs(p.sum() - v[t].sum()), dist=v[t].sum(), hard=abs(v[t[-1]] - v[a]) > 5))
    return pd.DataFrame(out)


if __name__ == "__main__":
    io = {k: d for k, d in pd.read_pickle(config.DRIVES_FILE).items() if k not in I.STATIONARY_DRIVES}
    train = {k: d for k, d in io.items() if k not in I.VALIDATION_DRIVES}
    val = {k: d for k, d in io.items() if k in I.VALIDATION_DRIVES and len(d) > 2400}
    six = {os.path.basename(p)[:-4]: pd.read_pickle(p) for p in sorted(glob.glob(f"{config.T7}/drives10hz/[!.]*.pkl")) if os.path.basename(p)[:-4].split("__")[3] in ("iPhone_15_Pro_Max", "Galaxy_S10", "Mi_11")}
    for k, d in six.items():
        six[k] = d[["ax", "ay", "az", "gx", "gy", "gz", "true_speed"]].assign(true_speed=lambda q: q.true_speed.interpolate(limit=30).fillna(0))
    comma = {os.path.basename(p)[:-4]: pd.read_pickle(p) for k in (3, 4) for p in sorted(glob.glob(f"{config.T7}/comma_drives_c{k}/[!.]*.pkl"))}
    comma = {f"{k}__{s}": g.reset_index(drop=True) for k, d in comma.items() for s, g in d.groupby("session") if len(g) > 3000}
    R_train, R_val, R_comma = X.build({**train, **six}), X.build(val), X.build(comma)
    res = []
    for trend, aug in ((False, False), (True, False), (False, True), (True, True)):
        A, y = pairs(R_train, trend, aug, np.random.default_rng(0))
        m = HGB(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=4).fit(A, y)
        arm = {(False, False): "base", (True, False): "trend", (False, True): "aug", (True, True): "trend + aug"}[(trend, aug)]
        for rows, label in ((R_val, "IO-VNBD validation"), (R_comma, "comma dev c3-c4")):
            r = score(m, rows, trend, np.random.default_rng(1), label); r["arm"] = arm; res.append(r)
        print(arm, "done, training rows", len(y), flush=True)
    D = pd.concat(res); D.to_csv(common.HERE + "/out/exp52_trend_aug.csv", index=False)
    f = lambda q: 100 * q.err.sum() / q.dist.sum()
    pd.set_option("display.width", 200)
    print(pd.concat({"all": D.groupby(["set", "arm", "L"]).apply(f, include_groups=False).unstack("L"), "hard": D[D.hard].groupby(["set", "arm", "L"]).apply(f, include_groups=False).unstack("L")}, axis=1).round(2).to_string())
