"""Experiment 24, sample, speed only. Forward acceleration as the tracker's motion input: each second the speed belief moves by rho * a before the comb is applied.
The forward axis and rho are fitted on GPS speed changes over the last 10 minutes. One attempt."""
import glob
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
os.environ["OMP_NUM_THREADS"] = "1"

import common
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import tyre

import idr_all_in_one_new as legacy

UP = os.path.dirname(common.HERE)
MEM = {"VW_Golf": 0.515, "VW_Passat": 0.4875, "comma_99c94dc7": 0.505, "comma_b0c9d232": 0.46}
VARIANTS = {"no accel, step 1": (False, 1.0), "accel, step 1": (True, 1.0), "accel, step 0.7": (True, 0.7), "accel, step 1.5": (True, 1.5)}


def flat_acc(d):
    acc = d[["ax", "ay", "az"]].values.astype(float)
    g = pd.DataFrame(acc).rolling(300, min_periods=100).mean().bfill().values
    up = -g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
    linear = acc - g
    flat = linear - (linear * up).sum(1, keepdims=True) * up
    x = np.cross(up, np.array([0.31, 0.57, 0.76]))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(up, x)
    return pd.DataFrame(np.c_[(flat * x).sum(1), (flat * y).sum(1)]).rolling(10, min_periods=1).mean().values[::10]


def fit_axis(f2, gps, s):
    rows = np.arange(max(s - 600, 5), s - 3)
    dv = (gps[rows + 3] - gps[rows - 2]) / 5.0
    a = pd.DataFrame(f2).rolling(5, center=True, min_periods=1).mean().values[rows]
    w = a.T @ dv
    size = np.linalg.norm(w)
    if size < 1e-6:
        return None
    n = w / size
    proj = a @ n
    return n, float(np.clip(proj @ dv / max(proj @ proj, 1e-6), 0.0, 1.2))


def track(tr, s, v0, tree, shifts, use_accel, step):
    grid = tyre.SPEEDS
    kernel = np.exp(-0.5 * (np.arange(-40, 41) * 0.1 / step) ** 2)
    p = np.exp(-0.5 * ((grid - v0) / 0.5) ** 2)
    ratio = tr.ratio(s)
    out = np.zeros(len(tree))
    for i, t in enumerate(tree):
        if ratio is None or (grid @ (p / p.sum()) < tr.GATE and t < tr.GATE):
            out[i] = t
            p = np.exp(-0.5 * ((grid - t) / 1.0) ** 2)
            continue
        if use_accel:
            p = np.interp(grid - shifts[i], grid, p, left=0.0, right=0.0) + 1e-12
        p = np.convolve(p, kernel, "same") * np.exp(-0.5 * ((grid - t) / tr.SIGMA_TREE) ** 2)
        row = s + 1 + i - tr.WINDOW
        if 0 <= row < len(tr.S):
            p = p * np.exp(tr.BETA * np.clip(tyre.comb(tr.S[row], tr.f, ratio), -3, 3))
        p /= p.sum()
        out[i] = grid @ p
    return out


def job(path):
    key = os.path.basename(path)[:-4]
    d = pd.read_pickle(path)
    car = key.split("__")[0]
    if key.startswith("comma"):
        if d.session.max() > 0:
            return []
        vert = np.load(f"{common.T7}/comma_vert/{key}.npy")
        F = legacy.ai_features(d[["ax", "ay", "az", "gx", "gy", "gz"]]).values
        name = "trees_comma_car1" if car.startswith("comma_99") else "trees_all_data"
    else:
        with np.load(f"{common.T7}/raw100/{key}.npz") as z:
            vert = z["x"][:, 0]
        with np.load(f"{UP}/out/hirate/{key}.npz", allow_pickle=False) as z:
            F = z["F"]
        name = f"trees_final_without_{car}"
    with open(f"{UP}/out/{name}.pkl", "rb") as f:
        model = pickle.load(f)
    v = d.true_speed.values[::10].astype(float)
    if "truth_ok" in d:
        v[~d.truth_ok.values[::10]] = np.nan
    gps = d.gps_speed.values[::10].astype(float)
    f2 = flat_acc(d)
    n = min(len(F), len(v), len(vert) // 100, len(f2))
    good = pd.Series(np.isfinite(v[:n])).rolling(122).min().shift(-121).fillna(0).values > 0
    cand = np.where(good & (v[:n] > 15) & (np.arange(n) >= 120) & (np.arange(n) < n - 125))[0]
    if not len(cand):
        return []
    tr = tyre.TyreTracker(vert, gps, MEM[car])
    rows = []
    for s in np.random.default_rng(sum(map(ord, key))).choice(cand, min(20, len(cand)), replace=False):
        s = int(s)
        fit = fit_axis(f2, gps, s)
        if fit is None:
            continue
        axis, rho = fit
        shifts = rho * f2[s + 1:s + 121] @ axis
        tree = model.predict_anchored(F, s, float(v[s]), 120)[0]
        true = v[s + 1:s + 121]
        for label, (use, step) in VARIANTS.items():
            g = track(tr, s, v[s], tree, shifts, use, step)
            for L in (30, 60, 120):
                rows.append(dict(method=label, group="comma" if key.startswith("comma") else "six", key=key, s=s, L=L, dist=true[:L].sum(), signed=g[:L].sum() - true[:L].sum(), speed_sd=true[:L].std(), rho=rho))
    return rows


if __name__ == "__main__":
    C = common.T7
    paths = sorted(glob.glob(f"{C}/comma_drives_c3/[!.]*.pkl"))[:12] + sorted(glob.glob(f"{C}/comma_drives_c2/[!.]*.pkl"))[:8] + [p for p in sorted(glob.glob(f"{C}/drives10hz/[!.]*.pkl")) if "Mi_11" in p or "Galaxy_S10" in p][:14]
    with ProcessPoolExecutor(8) as pool:
        r = pd.DataFrame(sum(pool.map(job, paths), []))
    r = r[r.dist > 20]
    r["err"], r["pct"] = r.signed.abs(), 100 * r.signed.abs() / r.dist
    pd.set_option("display.width", 170)
    t = lambda q: pd.Series(dict(n=len(q), median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean()))
    print("rho median", round(r.rho.median(), 2))
    print(r.groupby(["method", "L"], sort=False).apply(t, include_groups=False).round(2).unstack("L").drop(columns="n", level=0).to_string())
    print("\nspeed sd over 3 m/s, 60 s:")
    print(r[(r.L == 60) & (r.speed_sd > 3)].groupby(["group", "method"], sort=False).apply(t, include_groups=False).round(2).to_string())
