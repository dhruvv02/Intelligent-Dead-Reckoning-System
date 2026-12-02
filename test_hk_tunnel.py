"""Real tunnel: Hong Kong sea tunnel, about 1.7 km, GNSS blocked. Frozen system, run once, nothing tuned here.
GNSS is hidden from second 161, when the truth system's quality flag shows it was lost, to the tunnel exit at second 296.
Truth inside the tunnel is the survey system's own dead reckoning, which its authors put at about metre level.
GPS before the tunnel is truth plus 3 m noise, because the phone's own GPS is only available as raw RINEX."""
import math
import os
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import config
import engine_v11
import idr_all_in_one_new as legacy

legacy.MAP_DIR = Path("/Volumes/T7/idr_data/maps")
engine_v11.install()
engine_v11.install_gravity_yaw()
d = pd.read_pickle("/Volumes/T7/idr_data/urbannav/hk_tunnel.pkl")
with open(config.OUT / os.environ.get("TREES", "trees_all_data.pkl"), "rb") as f:
    models = pickle.load(f)
start, ends = 161 * legacy.HZ, {"tunnel exit (296 s)": 296 * legacy.HZ, "after exit (317 s)": 317 * legacy.HZ}
fixes = legacy.gps_fix_rows(d)
last = int(fixes[fixes <= start][-1])
run = legacy.DriveRun(d, models, legacy.FilterSettings(), save_at=sorted({start, last}), road_name="HK__Tunnel__1")
tx, ty = run.frame.to_xy(d.true_lat.values, d.true_lon.values)
v = d.true_speed.values
g, c = run.saved[last][1], run.saved[last][2]
print(f"before the tunnel: {start / 10:.0f} s of data, {v[:start].sum() / 10:.0f} m driven; gyro calibrated {g.ok}, compass {c.ok}; speed at entry {v[start]:.1f} m/s; speed source {run.speed_choice(last, seed=last)}")
print("map loaded:", run.road is not None)
rows = []
for label, end in ends.items():
    n = end - start
    dist = v[start:end].sum() / 10
    v0, c0 = d.gps_speed.values[last], math.radians(d.gps_course.values[last])
    t = (end - last) / 10
    px, py = run.gps_x[last] + v0 * t * math.sin(c0), run.gps_y[last] + v0 * t * math.cos(c0)
    rows.append(dict(judged=label, km=round(dist / 1000, 2), method="last fix", err_m=round(math.hypot(px - tx[end], py - ty[end])), pct=round(100 * math.hypot(px - tx[end], py - ty[end]) / dist, 1)))
    for m in ("2 gyro", "5 FULL", legacy.BEST):
        x, y = run.tunnel(start, n + 1, legacy.METHODS[m])
        e = float(np.hypot(x[-1] - tx[end], y[-1] - ty[end]))
        est = float(np.hypot(np.diff(x), np.diff(y)).sum())
        rows.append(dict(judged=label, km=round(dist / 1000, 2), method=m, err_m=round(e), pct=round(100 * e / dist, 1), est_km=round(est / 1000, 2)))
r = pd.DataFrame(rows)
r.to_csv(config.OUT / "hk_tunnel.csv", index=False)
print(r.to_string(index=False))
