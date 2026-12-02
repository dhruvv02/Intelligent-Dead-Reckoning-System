"""Experiment 8, sample only. Is speed from turns accurate, and how often is it available? Axis learned on the first 300 s, tested after that."""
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
         "STRIDE": [p for p in sorted(glob.glob(f"{C}/stride_drives/*.pkl"))]}
R, info = [], []
for group, paths in FILES.items():
    for p in paths:
        d = pd.read_pickle(p)
        if len(d) < 2000:
            continue
        rate, flat = turns.horizontal(d[["ax", "ay", "az"]].values.astype(float), d[["gx", "gy", "gz"]].values.astype(float))
        rate = rate - pd.Series(rate).rolling(600, min_periods=100).median().bfill().values
        gps = d.gps_speed.values.astype(float)
        rows = np.arange(100, min(3000, len(d) // 2))
        n, corr = turns.lateral_axis(flat, rate, gps, rows)
        if n is None:
            continue
        sign = 1.0
        a_lat = flat @ n
        for window in (20, 30, 50):
            v_turn = turns.speed_from_turn(a_lat, rate, window=window)
            test = np.arange(rows[-1], len(d))
            ok = test[np.isfinite(v_turn[test]) & (d.true_speed.values[test] > 0.5)]
            truth = d.true_speed.values.astype(float)[ok - window // 2]
            R.append(pd.DataFrame(dict(group=group, window=window, v=truth, est=v_turn[ok], row=ok, file=p[-40:])))
            if window == 30:
                km = d.true_speed.values[test].sum() / 10000
                events = np.sum(np.diff(np.r_[False, np.isfinite(v_turn[test]), False].astype(int)) == 1)
                info.append(dict(group=group, corr=corr, km=km, events=events, share=np.isfinite(v_turn[test]).mean()))
r = pd.concat(R)
r["err"] = (r.est - r.v).abs()
r["band"] = pd.cut(r.v, [0, 5, 10, 15, 20, 30, 45])
pd.set_option("display.width", 170)
print(pd.DataFrame(info).groupby("group", sort=False).agg(files=("km", "size"), corr=("corr", "median"), km=("km", "sum"), events=("events", "sum"), share=("share", "mean")).assign(per_km=lambda x: x.events / x.km).round(3).to_string())
f = lambda q: pd.Series(dict(n=len(q), mae=q.err.mean(), median_err=q.err.median(), bias=(q.est - q.v).mean(), w1=100 * (q.err < 1).mean(), w2=100 * (q.err < 2).mean(), pct=100 * q.err.sum() / q.v.sum()))
print(r.groupby(["window", "group"], sort=False).apply(f, include_groups=False).round(2).to_string())
print("\n3 s window by speed band:")
print(r[r.window == 30].groupby(["group", "band"], observed=True, sort=False).apply(f, include_groups=False).round(2).to_string())
