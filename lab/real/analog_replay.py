"""exp73: v17's gated analog in the PHONE engine (idr_app/.../live/AnalogSpeed.kt), replayed on our rides with ReplayTool.

  make RIDES CUTS.txt        simulated GPS cuts of 30 and 60 s inside stretches where GPS was really on, starting after the app's 2 minutes of learning
  score OUT_DIR [OUT_DIR..]  end error of each cut at the last dead-reckoning second, against the real (hidden) fix; distance = GPS speed summed

The phone runs the car models here (no vehicle file), which is when the analog is on. Truth is the same phone's GPS."""
import glob
import os
import sys

import numpy as np
import pandas as pd

if sys.argv[1] == "make":
    out = []
    for folder in sorted(glob.glob(sys.argv[2] + "/drive-*")):
        name = os.path.basename(folder)
        G = pd.read_csv(f"{folder}/Location.csv").sort_values("time")
        t0 = pd.read_csv(f"{folder}/TotalAcceleration.csv", usecols=["time"], nrows=1).time[0]
        t = (G.time.values - t0) / 1e9
        edges = np.r_[0, np.where(np.diff(t) > 3)[0] + 1, len(t)]
        for a, b in zip(edges[:-1], edges[1:]):
            start, end = max(t[a] + 6, 130.0), t[b - 1]
            for length in (30, 60):
                for s in np.arange(start, end - length - 1, 15.0):
                    out.append(f"{name} {s:.0f} {length}")
    open(sys.argv[3], "w").write("\n".join(out) + "\n")
    print(len(out), "cuts")
else:
    rows = []
    for d in sys.argv[2:]:
        for f in glob.glob(f"{d}/*__*_*.csv"):
            name, cut = os.path.basename(f)[:-4].split("__")
            s0, L = map(int, cut.split("_"))
            R = pd.read_csv(f)
            R = R[(R.second > s0) & (R.second <= s0 + L + 1)]                   # only the cut itself (fixed 7 Nov: earlier real GPS losses in the file were counted)
            dr = R[R.status.astype(str).str.startswith("DR")]
            if len(dr) < L - 5:
                continue
            e = dr.iloc[-1]
            err = np.hypot((e.lat - e.gps_lat) * 111320, (e.lon - e.gps_lon) * 111320 * np.cos(np.radians(e.gps_lat)))
            dist = dr.gps_speed.clip(lower=0).sum()
            if dist < 30 or e.gps_age > 2:
                continue
            rows.append(dict(arm=os.path.basename(d.rstrip("/")), ride=name[-8:], L=L, start=s0, err=err, dist=dist, v=3.6 * dist / len(dr)))
    D = pd.DataFrame(rows)
    keep = D.groupby(["ride", "L", "start"]).arm.transform("nunique") == D.arm.nunique()
    D = D[keep]
    D.to_csv(os.path.join(os.path.dirname(sys.argv[2].rstrip("/")), "exp73_scores.csv"), index=False)
    D["drift"] = 100 * D.err / D.dist
    g = D.groupby(["arm", "L"])
    print(pd.DataFrame({"total %": 100 * g.err.sum() / g.dist.sum(), "median %": g.drift.median(), "under 10 %": g.drift.apply(lambda x: 100 * (x < 10).mean()),
                        "p95 m": g.err.quantile(0.95), "cuts": g.size()}).round(2).to_string())
    print(D[D.L == 60].groupby(["ride", "arm"]).apply(lambda q: 100 * q.err.sum() / q.dist.sum(), include_groups=False).unstack().round(1).to_string())
