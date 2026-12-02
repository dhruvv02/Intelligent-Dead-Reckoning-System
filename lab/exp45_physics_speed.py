"""exp45, speed alone: physics-propagated speed. A 1-D Kalman filter per outage: predict v += k * a_fwd + c each second (forward acceleration
from the IMU-only axis of exp40), correct with the trees' anchored speed. k and c are fitted per vehicle on the 300 s of GPS speed before the
outage (past only), which also fixes the axis sign. Variants: trees alone, physics alone, fusion with several tree sigmas.
Data: IO-VNBD validation and comma chunks 3-4 (development), trees trained on IO training drives + six-phone (as exp40).
usage: python3 lab/exp45_physics_speed.py"""
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import common
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

import config
import idr_all_in_one_new as I
import exp40_forward as X

HZ = 10
FIT_S = 300


def accel_1hz(d):
    """Forward acceleration per second along the IMU-only axis (sign unresolved; the per-outage fit sorts it out)."""
    acc = d[["ax", "ay", "az"]].values.astype(float)
    gyr = d[["gx", "gy", "gz"]].values.astype(float)
    g = pd.DataFrame(acc).rolling(10 * HZ, min_periods=HZ).mean().bfill().values
    up = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
    lin = acc - g
    hor = lin - (lin * up).sum(1, keepdims=True) * up
    w = (gyr * up).sum(1)
    s = pd.DataFrame(hor * w[:, None]).rolling(300 * HZ, min_periods=30 * HZ).sum().values
    s = s - (s * up).sum(1, keepdims=True) * up
    left = s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9)
    af = (hor * np.cross(left, up)).sum(1)
    af[~np.isfinite(af)] = 0.0
    n = len(af) // HZ
    return af[:n * HZ].reshape(n, HZ).mean(1)


def table(item):
    name, d = item
    f = I.ai_features(d)
    a = accel_1hz(d)
    v = d["true_speed"].values[::HZ]
    gps = d["gps_speed"].values[::HZ] if "gps_speed" in d else v
    n = min(len(f), len(a), len(v), len(gps))
    return name, f.iloc[:n], a[:n], v[:n].astype(float), gps[:n].astype(float)


def fit_kc(a, gps, s):
    """dv(gps) ~ k a + c over the FIT_S seconds before s, on seconds where GPS changed (fresh fixes)."""
    lo = max(s - FIT_S, 1)
    idx = np.arange(lo, s - 1)
    dv = gps[idx + 1] - gps[idx]
    ok = np.isfinite(dv) & np.isfinite(a[idx]) & (gps[idx] > 1)
    if ok.sum() < 60 or np.std(a[idx][ok]) < 1e-6:
        return None
    A = np.c_[a[idx][ok], np.ones(ok.sum())]
    k, c = np.linalg.lstsq(A, dv[ok], rcond=None)[0]
    r = np.corrcoef(a[idx][ok], dv[ok])[0, 1]
    return k, c, r


def fuse(v0, tree, a, k, c, sig_tree, q=0.5):
    v, P, out = v0, 0.25, []
    for i in range(len(tree)):
        v = max(v + k * a[i] + c, 0.0)
        P += q ** 2
        K = P / (P + sig_tree ** 2)
        v = v + K * (tree[i] - v)
        P *= (1 - K)
        out.append(v)
    return np.array(out)


def evaluate(model, rows, label, rng):
    out = []
    for name, f, a, v, gps in rows:
        F = f.values.astype(np.float32)
        for L in (30, 60, 120):
            st = np.flatnonzero(v[:len(v) - L - 1] > 3)
            st = st[st > FIT_S + 5]
            for s in rng.choice(st, min(40, len(st)), replace=False) if len(st) else []:
                t = s + 1 + np.arange(L)
                v0 = gps[s]
                tree = np.clip(v0 + model.predict(np.c_[F[t], F[t] - F[s], np.full(L, v0), t - s]), 0, None)
                kc = fit_kc(a, gps, s)
                arms = {"trees alone": tree}
                if kc is not None:
                    k, c, r = kc
                    arms["physics alone"] = np.maximum(v0 + np.cumsum(k * a[t - 1] + c), 0)
                    for sg in (2.0, 3.0, 5.0):
                        arms[f"fusion, tree sd {sg:g}"] = fuse(v0, tree, a[t - 1], k, c, sg)
                    arms["fusion if fit r>0.4, tree sd 3"] = fuse(v0, tree, a[t - 1], k, c, 3.0) if abs(r) > 0.4 else tree
                for arm, p in arms.items():
                    out.append(dict(set=label, L=L, arm=arm, err=abs(p.sum() - v[t].sum()), dist=v[t].sum(), hard=abs(v[t[-1]] - v[s]) > 5))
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
    R_train = X.build({**train, **six})
    A, y = X.pairs(R_train, False, np.random.default_rng(0)); A[np.isinf(A)] = np.nan
    model = HGB(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=4).fit(A, y)
    with ProcessPoolExecutor(8) as pool:
        R_val, R_comma = list(pool.map(table, val.items())), list(pool.map(table, comma.items()))
    D = pd.concat([evaluate(model, R_val, "IO-VNBD validation", np.random.default_rng(1)), evaluate(model, R_comma, "comma dev c3-c4", np.random.default_rng(1))])
    D.to_csv(common.HERE + "/out/exp45_physics_speed.csv", index=False)
    keep = D.groupby(["set", "L"]).arm.transform(lambda s: True)
    f = lambda q: 100 * q.err.sum() / q.dist.sum()
    pd.set_option("display.width", 200)
    print(pd.concat({"all": D.groupby(["set", "arm", "L"]).apply(f, include_groups=False).unstack("L"), "hard": D[D.hard].groupby(["set", "arm", "L"]).apply(f, include_groups=False).unstack("L")}, axis=1).round(2).to_string())
