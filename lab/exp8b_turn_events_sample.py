"""Experiment 8b, sample only. One fair refinement of speed from turns: smooth over 1 s, learn the lateral axis only on real turns, judge whole turns.
A turn is a run of at least 2 s with smoothed turn rate above MIN_RATE. Estimate = sum(a * w) / sum(w * w) over the turn. Axis from rows before the turn."""
import glob

import common
import numpy as np
import pandas as pd
import turns

C = common.T7
MIN_RATES = (0.12, 0.2, 0.3)
FILES = {"six urban": sorted(glob.glob(f"{C}/drives10hz/VW_*Urban_Road__recording_[12]__*Mi_11.pkl")) + sorted(glob.glob(f"{C}/drives10hz/VW_*Urban_Road__recording_[12]__*iPhone_8_Plus.pkl")),
         "six other": sorted(glob.glob(f"{C}/drives10hz/VW_*Highway__recording_1__*Mi_11.pkl")) + sorted(glob.glob(f"{C}/drives10hz/VW_*Expressway__recording_1__*Mi_11.pkl")),
         "comma": sorted(glob.glob(f"{C}/comma_drives_c3/comma*2018-05-1*.pkl"))[:5],
         "Hong Kong": [f"{C}/urbannav/deep_drive/HK__DeepUrban__1__Xiaomi8.pkl"],
         "STRIDE": sorted(glob.glob(f"{C}/stride_drives/*.pkl"))}
R = []
for group, paths in FILES.items():
    for p in paths:
        d = pd.read_pickle(p)
        if len(d) < 2000:
            continue
        rate, flat = turns.horizontal(d[["ax", "ay", "az"]].values.astype(float), d[["gx", "gy", "gz"]].values.astype(float))
        rate = rate - pd.Series(rate).rolling(600, min_periods=100).median().bfill().values
        w = pd.Series(rate).rolling(10, min_periods=1).mean().values
        a = pd.DataFrame(flat).rolling(10, min_periods=1).mean().values
        gps, truth = d.gps_speed.values.astype(float), d.true_speed.values.astype(float)
        for min_rate in MIN_RATES:
            on = np.abs(w) > min_rate
            edges = np.diff(np.r_[0, on.astype(int), 0])
            for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
                if e - s < 20 or s < 600:
                    continue
                past = np.arange(max(s - 6000, 100), s)
                past = past[(np.abs(w[past]) > 0.05) & (gps[past] > 2)]
                if len(past) < 100:
                    continue
                target = gps[past] * w[past]
                n = a[past].T @ target
                size = np.linalg.norm(n)
                if size < 1e-6:
                    continue
                n /= size
                lat = a @ n
                part = np.arange(s, e)
                est = (lat[part] * w[part]).sum() / (w[part] ** 2).sum()
                R.append(dict(group=group, min_rate=min_rate, v=truth[part].mean(), est=est, sec=(e - s) / 10, sign=np.sign(w[part].mean()), corr=np.corrcoef(a[past] @ n, target)[0, 1], file=p[-30:]))
r = pd.DataFrame(R)
r["err"] = (r.est - r.v).abs()
r["band"] = pd.cut(r.v, [0, 5, 10, 15, 20, 45])
pd.set_option("display.width", 170)
f = lambda q: pd.Series(dict(turns=len(q), kmh=q.v.mean() * 3.6, mae=q.err.mean(), median_err=q.err.median(), bias=(q.est - q.v).mean(), rel=100 * q.err.sum() / q.v.sum(), w1=100 * (q.err < 1).mean(), corr=q["corr"].median()))
print(r.groupby(["min_rate", "group"], sort=False).apply(f, include_groups=False).round(2).to_string())
print("\nrate above 0.2, by band:")
print(r[r.min_rate == 0.2].groupby("band", observed=True).apply(f, include_groups=False).round(2).to_string())
print("\nleft against right, rate above 0.2:", r[r.min_rate == 0.2].groupby("sign").apply(lambda q: (q.est - q.v).mean(), include_groups=False).round(2).to_dict())
