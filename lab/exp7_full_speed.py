"""Experiment 7, full data, speed only, with cars and datasets the trees did not train on. Calibration from GPS speed before each outage.
Six-phone: all 5 phones, the car left out of training. Comma: car 2 (chunks 3-10) with trees trained on car 1 only, and car 1 with trees trained without comma.
Hong Kong and Bangladesh: trees without comma... none of these sets were in any training."""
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
LENGTHS = (30, 60, 120)
PER_FILE = 15
IMU = ["ax", "ay", "az", "gx", "gy", "gz"]


def load_model(name):
    with open(f"{UP}/out/{name}.pkl", "rb") as f:
        return pickle.load(f)


def outages(tracker, model, F, v, group, name, seed):
    n = min(tracker.n, len(F), len(v))
    rng = np.random.default_rng(seed)
    good = pd.Series(np.isfinite(v[:n])).rolling(122).min().shift(-121).fillna(0).values > 0
    cand = np.where(good & (v[:n] > 3) & (np.arange(n) >= 180) & (np.arange(n) < n - 125))[0]
    rows = []
    for s in (rng.choice(cand, min(PER_FILE, len(cand)), replace=False) if len(cand) else []):
        s = int(s)
        tree = model.predict_anchored(F, s, float(v[s]), 120)[0]
        state = tracker.start(s, v[s])
        tracked = np.array([tracker.step(state, s + 1 + i, t) for i, t in enumerate(tree)])
        true = v[s + 1:s + 121]
        for method, g in (("trees", tree), ("tracked", tracked), ("hold", np.full(120, v[s]))):
            for L in LENGTHS:
                rows.append(dict(group=group, name=name, method=method, s=s, L=L, v0=v[s], dist=true[:L].sum(), signed=g[:L].sum() - true[:L].sum(), calibrated=state["ratio"] is not None, ratio=state["ratio"] or 0.0))
    return rows


def job(a):
    kind, path = a
    key = os.path.basename(path)[:-4]
    if kind == "six":
        car = key.split("__")[0]
        d = pd.read_pickle(path)
        with np.load(f"{common.T7}/raw100/{key}.npz") as z:
            vert = z["x"][:, 0]
        with np.load(f"{UP}/out/hirate/{key}.npz", allow_pickle=False) as z:
            F = z["F"]
        v = d.true_speed.values[::10].astype(float)
        v[~d.truth_ok.values[::10]] = np.nan
        return outages(tyre.TyreTracker(vert, d.gps_speed.values[::10]), load_model(f"trees_final_without_{car}"), F, v, key.split("__")[1], key, sum(map(ord, key)))
    if kind == "comma":
        d = pd.read_pickle(path)
        vert = np.load(f"{common.T7}/comma_vert/{key}.npy")
        if d.session.max() > 0:                                # the longest piece without a missing minute
            sizes = d.groupby("session").size()
            s0 = int(sizes.idxmax())
            first = int(sizes.iloc[:s0].sum())
            d = d[d.session == s0].reset_index(drop=True)
            vert = vert[first * 10:(first + len(d)) * 10]
        F = legacy.ai_features(d[IMU]).values
        car2 = key.startswith("comma_99c9")
        model = load_model("trees_comma_car1" if car2 else "trees_all_data")
        return outages(tyre.TyreTracker(vert, d.gps_speed.values[::10]), model, F, d.true_speed.values[::10].astype(float), "comma car 2" if car2 else "comma car 1", key, sum(map(ord, key)))
    return []


def main():
    jobs = [("six", p) for p in sorted(glob.glob(f"{common.T7}/drives10hz/[!.]*.pkl"))]
    for k in ["", *[f"_c{i}" for i in range(2, 11)]]:
        jobs += [("comma", p) for p in sorted(glob.glob(f"{common.T7}/comma_drives{k}/[!.]*.pkl"))]
    print(len(jobs), "files", flush=True)
    with ProcessPoolExecutor(8) as pool:
        r = pd.DataFrame(sum(pool.map(job, jobs, chunksize=2), []))
    r = r[r.dist > 20]
    r["err"], r["pct"] = r.signed.abs(), 100 * r.signed.abs() / r.dist
    r.to_csv(f"{common.HERE}/out/exp7.csv", index=False)
    pd.set_option("display.width", 170)
    t = lambda q: pd.Series(dict(n=len(q), median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean(), ratio=1 + q.signed.sum() / q.dist.sum()))
    print(r.groupby(["group", "method", "L"], sort=False).apply(t, include_groups=False).round(2).unstack("L").drop(columns="n", level=0).to_string())
    r["band"] = pd.cut(r.v0, [0, 10, 15, 20, 25, 30, 45])
    print("\n60 s by start speed, all groups:")
    print(r[r.L == 60].groupby(["band", "method"], observed=True, sort=False).apply(t, include_groups=False).round(2).sort_index().to_string())
    c = r[(r.method == "tracked") & (r.L == 60)]
    print("\ncalibrated share by group:", c.groupby("group").calibrated.mean().round(2).to_dict())
    print("ratio by car:", c[c.calibrated].assign(car=c.name.str[:14]).groupby("car").ratio.describe()[["count", "25%", "50%", "75%"]].round(3).to_string())


if __name__ == "__main__":
    main()
