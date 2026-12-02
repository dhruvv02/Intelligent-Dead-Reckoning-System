"""What GPS does when it comes back, and how far behind the model and GPS run. From a ride's own log. usage: python3 gps_return.py DRIVE_FOLDER..."""
import json
import sys

import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 300)


def dist(a, b, c, d):
    return np.hypot((a - c) * 111320, (b - d) * 111320 * np.cos(np.radians(a)))


def wrap(a):
    return (a + 180) % 360 - 180


def lag(x, y, most=8):
    """Seconds by which y runs behind x, by the best correlation at a whole number of seconds."""
    best, value = 0, -2
    for k in range(-2, most + 1):
        a, b = (x[:-k], y[k:]) if k > 0 else ((x[-k:], y[:len(y) + k]) if k < 0 else (x, y))
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 15 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0:
            c = np.corrcoef(a[ok], b[ok])[0, 1]
            if c > value:
                best, value = k, c
    return best, round(float(value), 2)


for folder in sys.argv[1:]:
    folder = folder.rstrip("/")
    L = pd.read_csv(f"{folder}/LiveLog.csv")
    G = pd.read_csv(f"{folder}/Location.csv").sort_values("time").reset_index(drop=True)
    m = json.load(open(f"{folder}/Metadata.json"))
    t = (G.time.values - m["started_elapsed_ns"]) / 1e9
    print("=====", folder[-19:], "seconds", m["seconds"], "fix gap median", round(float(np.median(np.diff(t))), 2))
    # 1. how long until the model takes over after the last fix
    print(" takeover, model status after the last fix before each gap, and first fix back:")
    rows = []
    for i in np.where(np.diff(t) > 5)[0]:
        ta, tb = t[i], t[i + 1]
        after = L[L.second > ta]
        first_dr = after[after.status.str.startswith("DR")].second.min()
        back = G.iloc[i + 1:i + 16]
        e = L[L.second <= tb].iloc[-1]
        d0 = dist(e.est_lat, e.est_lon, back.latitude.values[0], back.longitude.values[0]) if pd.notna(e.est_lat) else np.nan
        # GPS's own jumps while settling: distance between fix k and where the settled track extrapolates back to
        settled = G.iloc[i + 11:i + 16]
        steps = np.hypot(np.diff(back.latitude) * 111320, np.diff(back.longitude) * 95000)
        v = back.speed.values
        rows.append(dict(gap_at=round(ta), gap_s=round(tb - ta), model_takes_over_after=round(first_dr - ta, 1) if pd.notna(first_dr) else None, model_vs_first_fix=round(d0, 1), acc_first=back.horizontalAccuracy.values[0], acc_5=back.horizontalAccuracy.values[min(5, len(back) - 1)], acc_10=back.horizontalAccuracy.values[min(10, len(back) - 1)], first_speed=round(v[0] * 3.6), v_5=round(v[min(5, len(v) - 1)] * 3.6), first_bearing=round(back.bearing.values[0]), b_5=round(back.bearing.values[min(5, len(v) - 1)]), model_heading=None, max_step=round(float(np.max(steps)), 1) if len(steps) else None))
    print(pd.DataFrame(rows).to_string(index=False))
    # 2. model behind GPS while GPS is on
    on = L[(L.status != "DR") & (L.status != "DR+MAP") & L.gps_lat.notna() & L.est_lat.notna()].copy()
    if len(on):
        gap = dist(on.est_lat.values, on.est_lon.values, on.gps_lat.values, on.gps_lon.values)
        speed = np.interp(on.second.values, t, G.speed.values)
        moving = speed > 3
        print(f" GPS on: model to GPS gap median {np.median(gap[moving]):.1f} m at {np.median(speed[moving]) * 3.6:.0f} km/h, so {np.median(gap[moving] / speed[moving]):.1f} s")
    # 3. expected speed against GPS speed, wherever both exist
    grid = L.second.values.astype(float)
    gps_speed = np.interp(grid, t, G.speed.values)
    near = np.abs(np.array([t[min(np.searchsorted(t, s), len(t) - 1)] - s for s in grid])) < 1.5
    gps_speed[~near] = np.nan
    print(" model speed against GPS speed, whole ride: lag (s), correlation", lag(gps_speed, L.speed.values.astype(float)), "mean abs km/h", round(float(np.nanmean(np.abs(gps_speed - L.speed.values)) * 3.6), 1))
