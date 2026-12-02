"""The real test: GPS really was lost in these drives, with nothing simulated. Settings are frozen; nothing here tunes them.
The estimate is judged where the RTK receiver has its signal again, and distance comes from the real OBD speed.
usage: python3 test_real_gps_loss.py"""
import glob
import math
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import networkx as nx
import numpy as np
import pandas as pd

import config
import engine_v11
import idr_all_in_one_new as legacy
from own_car import OwnCarBlend
from pathlib import Path

legacy.MAP_DIR = Path("/Volumes/T7/idr_data/maps")
engine_v11.install()
MIN_GAP_S = 8
METHODS = ("2 gyro", legacy.BEST, "8 vehicle speed+map")
legacy.DriveRun._obd_speed = staticmethod(lambda drive: np.round(drive["real_obd"].values[::legacy.HZ] * 3.6) / 3.6)


def tunnel_near(recording, frame, x, y):
    """Metres to the nearest road tagged as a tunnel on the map."""
    G = nx.read_graphml(legacy.MAP_DIR / f"{recording}.graphml", force_multigraph=True)
    best = math.inf
    for u, v, data in G.edges(data=True):
        if str(data.get("tunnel", "")) not in ("", "no", "False", "nan"):
            for n in (u, v):
                a, b = frame.to_xy(np.array([float(G.nodes[n]["y"])]), np.array([float(G.nodes[n]["x"])]))
                best = min(best, float(np.hypot(a[0] - x, b[0] - y)))
    return best


rows = []
for path in sorted(glob.glob("/Volumes/T7/idr_data/drives10hz/[!.]*.pkl")):
    key = os.path.basename(path)[:-4]
    car, env, rec, phone = key.split("__")
    recording = f"{car}__{env}__{rec}"
    d = pd.read_pickle(path)
    fixes = legacy.gps_fix_rows(d)
    gaps = np.diff(fixes) / legacy.HZ
    v = d.real_obd.values
    events = [(int(fixes[i]), int(fixes[i + 1])) for i in np.where(gaps >= MIN_GAP_S)[0] if v[fixes[i]:fixes[i + 1]].mean() > 3 and fixes[i] > 300]
    if not events:
        continue
    with open(config.OUT / f"trees_road_without_{car}.pkl", "rb") as f:
        models = pickle.load(f)
    with np.load(config.OUT / "hirate" / f"{key}.npz", allow_pickle=False) as z:
        B = z["B"][:, ~np.isnan(z["B"]).all(0)]
        high = np.c_[z["F"], pd.DataFrame(B).rolling(5, min_periods=1).mean().values, B]
    gps = d["gps_speed"].values[::legacy.HZ].astype(float)
    n = min(len(high), len(gps))
    models = OwnCarBlend(models, high[:n], gps[:n])
    run = legacy.DriveRun(d, models, legacy.FilterSettings(), save_at=sorted({e[0] for e in events}), road_name=recording)
    tx, ty = run.frame.to_xy(d.true_lat.values, d.true_lon.values)
    good = np.where(d.truth_ok.values)[0]
    for s, back in events:
        after = good[good >= back]
        if not len(after) or (after[0] - back) > 300:          # no RTK soon after the return: judge against nothing
            rows.append(dict(key=key, start_s=s // 10, gap_s=(back - s) // 10, note="no truth nearby"))
            continue
        e = int(after[0])
        dist = float(v[s:e].sum() / legacy.HZ)
        row = dict(key=key, start_s=s // 10, gap_s=(back - s) // 10, judged_s=(e - s) // 10, km=round(dist / 1000, 2), tunnel_m=round(tunnel_near(recording, run.frame, tx[s], ty[s])))
        v0, c0 = d.gps_speed.values[s], math.radians(d.gps_course.values[s])
        t = (e - s) / legacy.HZ
        lx, ly = run.gps_x[s] + v0 * t * math.sin(c0), run.gps_y[s] + v0 * t * math.cos(c0)
        row["last_fix_pct"] = round(100 * math.hypot(lx - tx[e], ly - ty[e]) / dist, 1)
        for method in METHODS:
            x, y = run.tunnel(s, e - s + 1, legacy.METHODS[method])
            row[method.split()[0] + "_err_m"] = round(float(np.hypot(x[-1] - tx[e], y[-1] - ty[e])))
            row[method.split()[0] + "_pct"] = round(100 * float(np.hypot(x[-1] - tx[e], y[-1] - ty[e])) / dist, 1)
        rows.append(row)
r = pd.DataFrame(rows)
r.to_csv(config.OUT / "real_gps_loss.csv", index=False)
pd.set_option("display.width", 190, "display.max_columns", 30)
print(r.to_string(index=False))
