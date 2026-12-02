"""Experiment 17, sample only, speed only. Practice outages: at several moments in the last 10 minutes, pretend GPS was lost, run the trees and compare with the GPS
we really have. That measures how the trees are wrong on this car and in this traffic right now. Applied to the real outage as:
  scale: all speeds multiplied by practice distance ratio; additive: a correction by seconds since the anchor. Both shrunk towards no change while practice is short.
Only outages with start speed close to the real one count, in 'matched' variants."""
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
H = 600
N_PRACTICE = 40
LEN = 120


def practice(model, F, gps, s, rng, matched=None):
    """Mean difference between GPS and trees, by seconds since the anchor, over practice outages before s. Past data only."""
    low = max(s - H, 10)
    high = s - LEN - 1
    if high <= low:
        return None
    c = np.arange(low, high)
    c = c[gps[c] > 3]
    if matched is not None:
        c = c[np.abs(gps[c] - matched) <= max(4.0, 0.4 * matched)]
    if len(c) < 5:
        return None
    pick = rng.choice(c, min(N_PRACTICE, len(c)), replace=False)
    pred = np.array([model.predict_anchored(F, int(a), float(gps[a]), LEN)[0] for a in pick])
    real = np.array([gps[int(a) + 1:int(a) + 1 + LEN] for a in pick])
    return pred, real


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
        for label, match in (("all", None), ("matched", float(v[s]))):
            got = practice(model, F, gps, s, np.random.default_rng(s), match)
            if got is None:
                guesses[f"scale {label}"] = guesses[f"additive {label}"] = tree
                continue
            pred, real = got
            shrink = len(pred) / (len(pred) + 10.0)
            k = real.sum() / max(pred.sum(), 1.0)
            k = 1 + shrink * (np.clip(k, 0.5, 1.5) - 1)
            guesses[f"scale {label}"] = v[s] + 0 * tree + k * (tree - v[s]) if False else k * tree
            diff = pd.Series((real - pred).mean(0)).rolling(15, center=True, min_periods=1).mean().values
            guesses[f"additive {label}"] = np.clip(tree + shrink * diff, 0, None)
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
r = r[r.dist > 20]
r["err"], r["pct"] = r.signed.abs(), 100 * r.signed.abs() / r.dist
r.to_csv(f"{common.HERE}/out/exp17.csv", index=False)
pd.set_option("display.width", 170)
t = lambda q: pd.Series(dict(n=len(q), median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean(), ratio=1 + q.signed.sum() / q.dist.sum()))
print(r.groupby(["method", "L"], sort=False).apply(t, include_groups=False).round(2).unstack("L").drop(columns="n", level=0).to_string())
print(r[r.L == 60].groupby(["group", "method"], sort=False).apply(t, include_groups=False).round(2).to_string())
r["band"] = pd.cut(r.v0, [0, 8, 15, 25, 60])
print(r[r.L == 60].groupby(["band", "method"], observed=True).apply(t, include_groups=False).round(2).to_string())
