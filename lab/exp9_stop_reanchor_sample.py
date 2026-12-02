"""Experiment 9, sample only. Stop re-anchoring: a detected stop gives speed 0, as good as a fresh speed reading. After it, speed changes are measured
from the stop, not from the outage start. Speed only. 'trees+stops' sets speed 0 while stopped, as the current filter effectively does; 'reanchor' also restarts."""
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
HOLDS = (1, 2, 3)
THRESHOLDS = (0.5, 0.7)


def reanchored(model, F, p_stop, s, v0, n, threshold, hold):
    out, anchor, base, run = np.zeros(n), s, v0, 0
    tree = model.predict_anchored(F, anchor, base, n)[0]
    offset = 0
    for i in range(n):
        t = s + 1 + i
        stopped = t < len(p_stop) and p_stop[t] > threshold
        run = run + 1 if stopped else 0
        if stopped:
            out[i] = 0.0
            if run >= hold:
                anchor, base, offset = t, 0.0, i + 1
                tree = model.predict_anchored(F, anchor, 0.0, n - offset)[0] if n - offset > 0 else tree
        else:
            k = i - offset
            out[i] = tree[k] if k < len(tree) else 0.0
    return out


def run(group, name, d, model, n_out=20):
    v = d.true_speed.values[::10].astype(float)
    if "truth_ok" in d:
        v[~d.truth_ok.values[::10]] = np.nan
    ai = legacy.ai_outputs(d, model)
    F, p_stop = ai["F"], ai["p_stop"]
    n = min(len(F), len(v))
    rng = np.random.default_rng(sum(map(ord, name)))
    good = pd.Series(np.isfinite(v[:n])).rolling(122).min().shift(-121).fillna(0).values > 0
    cand = np.where(good & (v[:n] > 3) & (np.arange(n) >= 60) & (np.arange(n) < n - 125))[0]
    rows = []
    for s in (rng.choice(cand, min(n_out, len(cand)), replace=False) if len(cand) else []):
        s = int(s)
        true = v[s + 1:s + 121]
        tree = model.predict_anchored(F, s, float(v[s]), 120)[0]
        stops = np.where(p_stop[s + 1:s + 121] > 0.5, 0.0, tree)
        guesses = {"trees": tree, "trees+stops": stops}
        for th in THRESHOLDS:
            for hold in HOLDS:
                guesses[f"reanchor p{th} hold{hold}"] = reanchored(model, F, p_stop, s, float(v[s]), 120, th, hold)
        for k, g in guesses.items():
            for L in (30, 60, 120):
                rows.append(dict(group=group, name=name, method=k, s=s, L=L, v0=v[s], dist=true[:L].sum(), signed=g[:L].sum() - true[:L].sum(), stopped=(true[:L] < 0.5).mean()))
    return rows


C = common.T7
R = []
wg, wp, c1, final = load("trees_final_without_VW_Golf"), load("trees_final_without_VW_Passat"), load("trees_comma_car1"), load("trees_final")
for p in sorted(glob.glob(f"{C}/drives10hz/VW_*Urban_Road__recording_[1234]__*.pkl")):
    key = os.path.basename(p)[:-4]
    if key.split("__")[3] in ("Mi_11", "iPhone_8_Plus"):
        R += run("six urban", key, pd.read_pickle(p), wg if "Golf" in key else wp)
for p in sorted(glob.glob(f"{C}/drives10hz/VW_*Expressway__recording_1__*Mi_11.pkl")):
    R += run("six expressway", os.path.basename(p), pd.read_pickle(p), wg if "Golf" in p else wp)
R += run("Hong Kong", "hk", pd.read_pickle(f"{C}/urbannav/deep_drive/HK__DeepUrban__1__Xiaomi8.pkl"), final, 60)
for p in sorted(glob.glob(f"{C}/stride_drives/*.pkl")):
    R += run("STRIDE", os.path.basename(p), pd.read_pickle(p), final)
for p in sorted(glob.glob(f"{C}/comma_drives_c3/*.pkl"))[:8]:
    d = pd.read_pickle(p)
    if d.session.max() == 0:
        R += run("comma", os.path.basename(p), d, c1)
r = pd.DataFrame(R)
r = r[r.dist > 20]
r["err"], r["pct"] = r.signed.abs(), 100 * r.signed.abs() / r.dist
r.to_csv(f"{common.HERE}/out/exp9.csv", index=False)
pd.set_option("display.width", 170)
t = lambda q: pd.Series(dict(n=len(q), median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean(), ratio=1 + q.signed.sum() / q.dist.sum()))
print(r.groupby(["method", "L"], sort=False).apply(t, include_groups=False).round(2).unstack("L").drop(columns="n", level=0).to_string())
print("\n60 s by group, total % and under 10 %:")
q = r[(r.L == 60) & r.method.isin(["trees", "trees+stops", "reanchor p0.5 hold2", "reanchor p0.7 hold2"])]
print(q.groupby(["group", "method"], sort=False).apply(t, include_groups=False).round(2).to_string())
print("\noutages containing a real stop (>5 % of time), 120 s:")
q = r[(r.L == 120) & (r.stopped > 0.05) & r.method.isin(["trees", "trees+stops", "reanchor p0.5 hold2", "reanchor p0.7 hold2"])]
print(q.groupby("method", sort=False).apply(t, include_groups=False).round(2).to_string())
