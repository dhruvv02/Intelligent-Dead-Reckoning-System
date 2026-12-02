"""Experiment 26, sample. Is the road map shifted from where GPS and truth say the car is? From each truth point, the nearest road piece heading the same way:
how far, and in which direction. A shift that keeps the same direction along a drive is a map registration error, which could be measured from GPS before an outage and removed.
Also: random scatter (real lane position and map drawing errors), and the same for the phone's GPS, which is what the system could really calibrate on."""
import glob
import os
import sys

import common
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import idr_all_in_one_new as legacy
from pathlib import Path

C = common.T7
SETS = {"six highway": (f"{C}/drives10hz/VW_*Highway__*__Mi_11.pkl", f"{C}/maps"), "six expressway": (f"{C}/drives10hz/VW_*Expressway__*__Mi_11.pkl", f"{C}/maps"), "six urban": (f"{C}/drives10hz/VW_*Urban_Road__*__Mi_11.pkl", f"{C}/maps"), "comma California": (f"{C}/comma_drives_c6/[!.]*.pkl", f"{C}/comma_maps"), "Hong Kong": (f"{C}/urbannav/deep_drive/[!.]*.pkl", f"{C}/urbannav/deep_maps")}
R = []
for group, (pattern, maps) in SETS.items():
    legacy.MAP_DIR = Path(maps)
    for p in sorted(glob.glob(pattern))[:8]:
        key = os.path.basename(p)[:-4]
        d = pd.read_pickle(p)
        frame = legacy.LocalFrame(d.true_lat.values[0], d.true_lon.values[0])
        road = legacy.RoadGraph.load(key.rsplit("__", 1)[0], frame)
        if road is None:
            continue
        rows = np.arange(0, len(d), 50)
        rows = rows[d.true_speed.values[rows] > 5]
        if "truth_ok" in d:
            rows = rows[d.truth_ok.values[rows]]
        tx, ty = frame.to_xy(d.true_lat.values, d.true_lon.values)
        gx, gy = frame.to_xy(d.gps_lat.values, d.gps_lon.values)
        h = np.radians(d.true_heading.values)
        out = []
        for i in rows:
            near = road.start_candidates(tx[i], ty[i], h[i], radius=40.0)
            if not near:
                out.append((i, np.nan, np.nan, np.nan, np.nan))
                continue
            e, s, _ = min(near, key=lambda c: c[2])
            x, y, b = road.locate(np.array([int(e)]), np.array([float(s)]))
            out.append((i, tx[i] - x[0], ty[i] - y[0], gx[i] - x[0], gy[i] - y[0]))
        o = pd.DataFrame(out, columns=["i", "dx", "dy", "gdx", "gdy"]).dropna()
        if len(o) < 10:
            continue
        o["size"] = np.hypot(o.dx, o.dy)
        mx, my = o.dx.median(), o.dy.median()
        R.append(dict(group=group, key=key[-44:], n=len(o), matched=len(o) / max(len(rows), 1), median_m=o["size"].median(), p90_m=o["size"].quantile(.9), shift_e=mx, shift_n=my, shift_m=np.hypot(mx, my), scatter_m=np.hypot(o.dx - mx, o.dy - my).median(), gps_shift_m=np.hypot(o.gdx.median(), o.gdy.median()), gps_truth_m=np.hypot(o.gdx - o.dx, o.gdy - o.dy).median()))
r = pd.DataFrame(R)
r.to_csv(f"{common.HERE}/out/exp26.csv", index=False)
pd.set_option("display.width", 170)
print(r.groupby("group", sort=False)[["n", "matched", "median_m", "p90_m", "shift_m", "scatter_m", "gps_shift_m", "gps_truth_m"]].median().round(1).to_string())
print("\nshift east and north by drive (m):")
print(r[["group", "key", "shift_e", "shift_n", "scatter_m"]].round(1).head(24).to_string(index=False))
