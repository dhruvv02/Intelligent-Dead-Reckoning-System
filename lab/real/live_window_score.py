"""Scores replays of the app's own live-test windows (cuts made by lab/out/nov7_live_cuts.txt), stopped windows included.
Per window: error at the last dead-reckoning second against the real fix; the model's distance (as the app scores: total = sum of errors /
sum of model distances) and the GPS distance. Also the error summed over windows where the car was stopped most of the time.
usage: python3 live_window_score.py OUT_DIR [OUT_DIR ...]"""
import glob
import os
import sys

import numpy as np
import pandas as pd

rows = []
for d in sys.argv[1:]:
    for f in glob.glob(f"{d}/*__*_*.csv"):
        name, cut = os.path.basename(f)[:-4].split("__")
        s0, L = cut.split("_")
        R = pd.read_csv(f)
        R = R[(R.second > float(s0)) & (R.second <= float(s0) + int(L) + 1)]          # only the cut itself, not earlier real GPS losses in the file
        dr = R[R.status.astype(str).str.startswith("DR")].dropna(subset=["lat"])
        if len(dr) < 2:
            continue
        e = dr.iloc[-1]
        err = float(np.hypot((e.lat - e.gps_lat) * 111320, (e.lon - e.gps_lon) * 111320 * np.cos(np.radians(e.gps_lat))))
        gps_v = dr.gps_speed.clip(lower=0)
        rows.append(dict(arm=os.path.basename(d.rstrip("/")), ride=name[-8:], start=float(s0), L=int(L), err=err, model_dist=dr.speed.sum(),
                         gps_dist=gps_v.sum(), stopped_share=float((gps_v < 0.5).mean())))
D = pd.DataFrame(rows)
keep = D.groupby(["ride", "start"]).arm.transform("nunique") == D.arm.nunique()
D = D[keep]


def summ(g):
    moving = g[g.gps_dist >= 20]
    return pd.Series({"windows": len(g), "total % (app style)": 100 * g.err.sum() / g.model_dist.sum(), "total % of GPS distance": 100 * moving.err.sum() / moving.gps_dist.sum(),
                      "median m": g.err.median(), "p95 m": g.err.quantile(0.95), "sum of errors m": g.err.sum(),
                      "error at stops m": g[g.stopped_share > 0.8].err.sum(), "stopped windows": int((g.stopped_share > 0.8).sum())})


pd.set_option("display.width", 220)
print(D.groupby("arm").apply(summ, include_groups=False).round(1).to_string())
print(D.groupby(["ride", "arm"]).apply(lambda g: round(100 * g.err.sum() / g.model_dist.sum(), 1), include_groups=False).unstack().to_string())
