"""Experiment 25, sample, speed only. What shape should the practice correction have? All from the same practice outages, past data only.
  additive: by seconds since the anchor (current). linear: real = a * predicted + b. binned: by predicted speed band. both: binned, then additive on what remains."""
import glob
import os
import pickle

import common
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import idr_all_in_one_new as legacy

UP = os.path.dirname(common.HERE)
load = lambda n: pickle.load(open(f"{UP}/out/{n}.pkl", "rb"))
H, N, LEN = 600, 40, 120
EDGES = np.array([0, 3, 6, 9, 12, 15, 20, 25, 30, 60.0])


def run(group, name, d, model, n_out=15):
    v = d.true_speed.values[::10].astype(float)
    if "truth_ok" in d:
        v[~d.truth_ok.values[::10]] = np.nan
    gps = d.gps_speed.values[::10].astype(float)
    F = legacy.ai_outputs(d, model)["F"]
    n = min(len(F), len(v))
    rng = np.random.default_rng(sum(map(ord, name)))
    good = pd.Series(np.isfinite(v[:n])).rolling(122).min().shift(-121).fillna(0).values > 0
    cand = np.where(good & (v[:n] > 3) & (np.arange(n) >= 240) & (np.arange(n) < n - 125))[0]
    rows = []
    for s in (rng.choice(cand, min(n_out, len(cand)), replace=False) if len(cand) else []):
        s = int(s)
        true = v[s + 1:s + 121]
        tree = model.predict_anchored(F, s, float(v[s]), 120)[0]
        guesses = {"trees": tree}
        c = np.arange(max(s - H, 10), s - LEN - 1)
        c = c[gps[c] > 3] if len(c) else c
        if len(c) >= 5:
            pick = np.random.default_rng(s).choice(c, min(N, len(c)), replace=False)
            pred = np.array([model.predict_anchored(F, int(a), float(gps[a]), LEN)[0] for a in pick])
            real = np.array([gps[int(a) + 1:int(a) + 1 + LEN] for a in pick])
            shrink = len(pick) / (len(pick) + 10.0)
            add = shrink * pd.Series((real - pred).mean(0)).rolling(15, center=True, min_periods=1).mean().values
            guesses["additive"] = np.clip(tree + add, 0, None)
            x, y = pred.ravel(), real.ravel()
            A = np.c_[x, np.ones(len(x))]
            w = np.linalg.solve(A.T @ A + 1e4 * np.eye(2), A.T @ y + 1e4 * np.array([1.0, 0.0]))
            guesses["linear"] = np.clip(w[0] * tree + w[1], 0, None)
            bins = np.digitize(x, EDGES) - 1
            gap = np.zeros(len(EDGES))
            for b in range(len(EDGES)):
                on = bins == b
                gap[b] = (y[on] - x[on]).sum() / (on.sum() + 200.0) if on.any() else 0.0     # 200 s of prior at no change
            binned = np.clip(tree + gap[np.digitize(tree, EDGES) - 1], 0, None)
            guesses["binned"] = binned
            after = pred + gap[bins].reshape(pred.shape)
            add2 = shrink * pd.Series((real - after).mean(0)).rolling(15, center=True, min_periods=1).mean().values
            guesses["binned+additive"] = np.clip(binned + add2, 0, None)
        for key, g in guesses.items():
            for L in (30, 60, 120):
                rows.append(dict(group=group, name=name, method=key, s=s, L=L, v0=v[s], dist=true[:L].sum(), signed=g[:L].sum() - true[:L].sum()))
    return rows


C = common.T7
R = []
wg, wp, c1, final = load("trees_final_without_VW_Golf"), load("trees_final_without_VW_Passat"), load("trees_comma_car1"), load("trees_final")
for p in sorted(glob.glob(f"{C}/drives10hz/VW_*__recording_[12]__*.pkl")):
    key = os.path.basename(p)[:-4]
    if key.split("__")[3] in ("Mi_11", "iPhone_8_Plus"):
        R += run(key.split("__")[1], key, pd.read_pickle(p), wg if "Golf" in key else wp)
R += run("Hong Kong", "hk", pd.read_pickle(f"{C}/urbannav/deep_drive/HK__DeepUrban__1__Xiaomi8.pkl"), final, 60)
for p in sorted(glob.glob(f"{C}/stride_drives/[!.]*.pkl")) + sorted(glob.glob(f"{C}/roadsens_drives/[!.]*.pkl")):
    R += run("Bangladesh", os.path.basename(p), pd.read_pickle(p), final, 25)
for p in sorted(glob.glob(f"{C}/comma_drives_c3/[!.]*.pkl"))[:10]:
    d = pd.read_pickle(p)
    if d.session.max() == 0:
        R += run("comma", os.path.basename(p), d, c1)
r = pd.DataFrame(R)
keep = r[r.method == "additive"][["name", "s"]].drop_duplicates()
r = r.merge(keep, on=["name", "s"])
r = r[r.dist > 20]
r["err"], r["pct"] = r.signed.abs(), 100 * r.signed.abs() / r.dist
pd.set_option("display.width", 170)
t = lambda q: pd.Series(dict(n=len(q), median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean(), ratio=1 + q.signed.sum() / q.dist.sum()))
print(r.groupby(["method", "L"], sort=False).apply(t, include_groups=False).round(2).unstack("L").drop(columns="n", level=0).to_string())
print(r[r.L == 60].groupby(["group", "method"], sort=False).apply(t, include_groups=False).round(2).to_string())
r["band"] = pd.cut(r.v0, [0, 8, 15, 25, 60])
print(r[r.L == 60].groupby(["band", "method"], observed=True).apply(t, include_groups=False).round(2).to_string())
