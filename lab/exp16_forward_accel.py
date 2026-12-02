"""Experiment 16, sample only. How well does integrating forward acceleration predict real speed changes? The forward axis comes from GPS before the test part.
Scored on speed change over several horizons, against predicting no change. Variants: raw, and with a slow mean removed (road slope and gravity leak)."""
import glob

import common
import numpy as np
import pandas as pd
import turns

C = common.T7
FILES = {"six urban": sorted(glob.glob(f"{C}/drives10hz/VW_*Urban_Road__recording_[12]__*Mi_11.pkl")) + sorted(glob.glob(f"{C}/drives10hz/VW_*Urban_Road__recording_[12]__*iPhone_8_Plus.pkl")),
         "six highway": sorted(glob.glob(f"{C}/drives10hz/VW_*Highway__recording_1__*Mi_11.pkl")),
         "comma": sorted(glob.glob(f"{C}/comma_drives_c3/comma*2018-05-1*.pkl"))[:5],
         "Hong Kong": [f"{C}/urbannav/deep_drive/HK__DeepUrban__1__Xiaomi8.pkl"],
         "STRIDE": sorted(glob.glob(f"{C}/stride_drives/*.pkl"))}
HORIZONS = (2, 5, 10, 20, 30, 60)
R, info = [], []
for group, paths in FILES.items():
    for p in paths:
        d = pd.read_pickle(p)
        if len(d) < 3000:
            continue
        acc = d[["ax", "ay", "az"]].values.astype(float)
        gyro = d[["gx", "gy", "gz"]].values.astype(float)
        for gwin in (10, 30, 120):
            g = pd.DataFrame(acc).rolling(gwin * 10, min_periods=100).mean().bfill().values
            up = -g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
            linear = acc - g
            flat = linear - (linear * up).sum(1, keepdims=True) * up
            x = np.cross(up, np.array([0.31, 0.57, 0.76]))
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            y = np.cross(up, x)
            f2 = np.c_[(flat * x).sum(1), (flat * y).sum(1)]
            f2 = pd.DataFrame(f2).rolling(10, min_periods=1).mean().values
            gps = d.gps_speed.values.astype(float)
            dv = pd.Series(gps).rolling(10, min_periods=1).mean().diff(10).shift(-5).fillna(0).values    # m/s per second, centred
            cut = min(3000, len(d) // 2)
            rows = np.arange(100, cut)
            w = f2[rows].T @ dv[rows]
            size = np.linalg.norm(w)
            if size < 1e-6:
                continue
            n = w / size
            a = f2 @ n
            scale = float(a[rows] @ dv[rows] / max(a[rows] @ a[rows], 1e-6))
            corr = float(np.corrcoef(a[rows], dv[rows])[0, 1])
            if gwin == 30:
                info.append(dict(group=group, corr=corr, scale=scale))
            I = np.cumsum(a) / 10
            v = d.true_speed.values.astype(float)
            for h in HORIZONS:
                t = np.arange(cut, len(d) - h * 10, 10)
                pred = I[t + h * 10] - I[t]
                real = v[t + h * 10] - v[t]
                R.append(pd.DataFrame(dict(group=group, gwin=gwin, h=h, pred=pred, real=real, v0=v[t])))
r = pd.concat(R)
r["band"] = pd.cut(r.v0, [-1, 8, 15, 25, 60], labels=["0-8", "8-15", "15-25", "25+"])
pd.set_option("display.width", 170)
print(pd.DataFrame(info).groupby("group", sort=False).median().round(2).to_string())
f = lambda q: pd.Series(dict(n=len(q), mae=(q.pred - q.real).abs().mean(), none=q.real.abs().mean(), skill=1 - (q.pred - q.real).abs().mean() / max(q.real.abs().mean(), 1e-6), corr=np.corrcoef(q.pred, q.real)[0, 1], bias=(q.pred - q.real).mean()))
print("\nby horizon (s) and gravity window (s), all groups; skill above 0 beats predicting no change:")
print(r.groupby(["gwin", "h"]).apply(f, include_groups=False).round(2).to_string())
print("\ngravity window 30 s, by speed band:")
print(r[r.gwin == 30].groupby(["band", "h"], observed=True).apply(f, include_groups=False).round(2).to_string())
print("\ngravity window 30 s, horizon 10 s by group:")
print(r[(r.gwin == 30) & (r.h == 10)].groupby("group", sort=False).apply(f, include_groups=False).round(2).to_string())
