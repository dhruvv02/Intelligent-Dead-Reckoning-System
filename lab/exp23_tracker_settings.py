"""Experiment 23, sample, speed only. Does the tracker lag when traffic brakes? Tries step size, comb weight and window on start speeds above the gate, on 8 comma drives per car and 10 six-phone files."""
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
GRID = [dict(SIGMA_STEP=1.0, BETA=3.0, WINDOW=4), dict(SIGMA_STEP=2.0, BETA=3.0, WINDOW=4), dict(SIGMA_STEP=3.0, BETA=3.0, WINDOW=4), dict(SIGMA_STEP=2.0, BETA=5.0, WINDOW=4), dict(SIGMA_STEP=1.0, BETA=5.0, WINDOW=4), dict(SIGMA_STEP=2.0, BETA=3.0, WINDOW=2), dict(SIGMA_STEP=1.0, BETA=3.0, WINDOW=2), dict(SIGMA_STEP=2.0, BETA=2.0, WINDOW=4)]
MEM = {"VW_Golf": 0.515, "VW_Passat": 0.4875, "comma_99c94dc7": 0.505, "comma_b0c9d232": 0.46}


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
    n = min(len(F), len(v), len(vert) // 100)
    good = pd.Series(np.isfinite(v[:n])).rolling(122).min().shift(-121).fillna(0).values > 0
    cand = np.where(good & (v[:n] > 15) & (np.arange(n) >= 60) & (np.arange(n) < n - 125))[0]
    if not len(cand):
        return []
    starts = np.random.default_rng(sum(map(ord, key))).choice(cand, min(20, len(cand)), replace=False)
    rows = []
    for g, cfg in enumerate(GRID):
        for k, val in cfg.items():
            setattr(tyre.TyreTracker, k, val)
        tr = tyre.TyreTracker(vert, gps, MEM[car])
        tr.kernel = np.exp(-0.5 * (np.arange(-40, 41) * 0.1 / cfg["SIGMA_STEP"]) ** 2)
        for s in starts:
            s = int(s)
            tree = model.predict_anchored(F, s, float(v[s]), 120)[0]
            st = tr.start(s, v[s])
            out = np.array([tr.step(st, s + 1 + i, t) for i, t in enumerate(tree)])
            true = v[s + 1:s + 121]
            for L in (30, 60, 120):
                rows.append(dict(g=g, group="comma" if key.startswith("comma") else "six", key=key, s=s, L=L, dist=true[:L].sum(), signed=out[:L].sum() - true[:L].sum(), speed_sd=true[:L].std(), tree=tree[:L].sum() - true[:L].sum()))
    return rows


if __name__ == "__main__":
    C = common.T7
    paths = sorted(glob.glob(f"{C}/comma_drives_c3/[!.]*.pkl"))[:12] + sorted(glob.glob(f"{C}/comma_drives_c2/[!.]*.pkl"))[:8] + [p for p in sorted(glob.glob(f"{C}/drives10hz/[!.]*.pkl")) if "Mi_11" in p or "Galaxy_S10" in p][:14]
    with ProcessPoolExecutor(8) as pool:
        r = pd.DataFrame(sum(pool.map(job, paths), []))
    r = r[r.dist > 20]
    r["err"], r["pct"] = r.signed.abs(), 100 * r.signed.abs() / r.dist
    r["hard"] = r.speed_sd > 3
    pd.set_option("display.width", 170)
    t = lambda q: pd.Series(dict(n=len(q), median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean()))
    base = r[r.g == 0].copy()
    base["err"], base["pct"] = base.tree.abs(), 100 * base.tree.abs() / base.dist
    print("trees alone, 60 s:", t(base[base.L == 60]).round(2).to_dict())
    print(pd.concat({str(GRID[g]): t(q[q.L == 60]).round(2) for g, q in r.groupby("g")}, axis=1).T.to_string())
    print("\nspeed changes a lot (sd over 3 m/s), 60 s:")
    print(pd.concat({str(GRID[g]): t(q[(q.L == 60) & q.hard]).round(2) for g, q in r.groupby("g")}, axis=1).T.to_string())
    print("\n120 s:")
    print(pd.concat({str(GRID[g]): t(q[q.L == 120]).round(2) for g, q in r.groupby("g")}, axis=1).T.to_string())
