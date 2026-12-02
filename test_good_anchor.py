"""Real degraded-GPS events: start from the latest fix, or from the last fix with good reported accuracy?
Phones keep reporting positions after losing satellites, with accuracy that gets steadily worse. Six-phone drives only.
usage: python3 test_good_anchor.py"""
import glob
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
from own_car import OwnCarBlend

legacy.MAP_DIR = Path("/Volumes/T7/idr_data/maps")
engine_v11.install()
engine_v11.install_gravity_yaw()
engine_v11.install_own_stop()
legacy.DriveRun._obd_speed = staticmethod(lambda drive: np.round(drive["real_obd"].values[::legacy.HZ] * 3.6) / 3.6)
GOOD, BAD, MIN_BAD_S, LOOK_BACK_S, AFTER_S = 30.0, 50.0, 8, 120, 60

rows = []
for path in sorted(glob.glob("/Volumes/T7/idr_data/drives10hz/[!.]*.pkl")):
    key = os.path.basename(path)[:-4]
    car, env, rec, phone = key.split("__")
    recording = f"{car}__{env}__{rec}"
    d = pd.read_pickle(path)
    a, v = d.gps_accuracy.values, d.real_obd.values
    fixes = legacy.gps_fix_rows(d)
    bad = (a > BAD) & (v > 3)
    edges = np.diff(np.r_[0, bad.astype(int), 0])
    events = [(s, e) for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]) if e - s >= MIN_BAD_S * legacy.HZ and s > 3000]
    if not events:
        continue
    with open(config.OUT / f"{os.environ.get('TREES', 'trees_road_without')}_{car}.pkl", "rb") as f:
        models = pickle.load(f)
    with np.load(config.OUT / "hirate" / f"{key}.npz", allow_pickle=False) as z:
        B = z["B"][:, ~np.isnan(z["B"]).all(0)]
        high = np.c_[z["F"], pd.DataFrame(B).rolling(5, min_periods=1).mean().values, B]
    gps = d["gps_speed"].values[::legacy.HZ].astype(float)
    n = min(len(high), len(gps))
    models = OwnCarBlend(models, high[:n], gps[:n])
    plan = []
    for s, e in events:
        late = int(fixes[fixes < e][-1])                        # the system today: the latest fix before things go wrong
        good = fixes[(fixes <= s) & (fixes >= s - LOOK_BACK_S * legacy.HZ) & (a[fixes] <= GOOD)]
        if not len(good):
            continue
        anchor = int(good[-1])
        ok = np.where(d.truth_ok.values[e:] & (a[e:] <= GOOD))[0]
        if not len(ok) or ok[0] > AFTER_S * legacy.HZ:
            continue
        plan.append((late, anchor, e + int(ok[0])))
    if not plan:
        continue
    run = legacy.DriveRun(d, models, legacy.FilterSettings(), save_at=sorted({x for p in plan for x in p[:2]}), road_name=recording)
    tx, ty = run.frame.to_xy(d.true_lat.values, d.true_lon.values)
    for late, anchor, end in plan:
        row = dict(key=f"{car[3:]} {env[:3]} {rec[-1]} {phone[:9]}", at_s=late // 10, anchor_age_s=(late - anchor) // 10, acc_at_late=round(float(a[late])), judged_after_s=(end - late) // 10)
        for name, start in (("latest", late), ("good", anchor)):
            dist = float(v[start:end].sum() / legacy.HZ)
            for method in (legacy.BEST, "8 vehicle speed+map"):
                x, y = run.tunnel(start, end - start + 1, legacy.METHODS[method])
                err = float(np.hypot(x[-1] - tx[end], y[-1] - ty[end]))
                row[f"{name}_{method[0]}_m"] = round(err)
            row[f"{name}_km"] = round(dist / 1000, 2)
        rows.append(row)
r = pd.DataFrame(rows)
r.to_csv(config.OUT / "good_anchor.csv", index=False)
pd.set_option("display.width", 190, "display.max_columns", 30)
print(r.to_string(index=False))
print("\nmedian error, m: AI + map", r.latest_6_m.median(), "->", r.good_6_m.median(), "| OBD + map", r.latest_8_m.median(), "->", r.good_8_m.median(), "| events", len(r))
print("total error %: AI + map", round(100 * r.latest_6_m.sum() / r.latest_km.sum() / 1000, 1), "->", round(100 * r.good_6_m.sum() / r.good_km.sum() / 1000, 1), "| OBD + map", round(100 * r.latest_8_m.sum() / r.latest_km.sum() / 1000, 1), "->", round(100 * r.good_8_m.sum() / r.good_km.sum() / 1000, 1))
