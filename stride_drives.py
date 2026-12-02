"""Turns STRIDE (Rajshahi, Bangladesh; Toyota car, phone on the dashboard; CC BY 4.0) into the system's 10 Hz input, reading the zip directly.
GPS is the phone's real 1 Hz log, with speed, course and accuracy. Truth is that same log, as the set has no independent truth,
so position errors of a few metres are not meaningful. There is no vehicle speed.

usage: python3 -I stride_drives.py /Volumes/T7/idr_data/stride/road_data.zip /Volumes/T7/idr_data/stride_drives
"""
import io
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sixphone_drives import block_mean, heading_from_track  # noqa: E402

HZ = 10
MIN_SECONDS = 45


def xyz(z, folder, name):
    d = pd.read_csv(io.BytesIO(z.read(f"{folder}/{name}.csv")), usecols=["time", "x", "y", "z"]).dropna().drop_duplicates("time").sort_values("time")
    return d["time"].values.astype(float), d[["x", "y", "z"]].values.astype(float)


def build(z, folder, index, out):
    loc = pd.read_csv(io.BytesIO(z.read(f"{folder}/Location.csv"))).sort_values("time")
    loc = loc[loc.latitude != 0]
    if len(loc) < 2 or (loc.time.values[-1] - loc.time.values[0]) / 1e9 < MIN_SECONDS:
        return None
    ta, a = xyz(z, folder, "Accelerometer")
    tg, g = xyz(z, folder, "Gravity")
    a = a + np.c_[[np.interp(ta, tg, g[:, i]) for i in range(3)]].T   # the log keeps motion and gravity apart
    ty, y = xyz(z, folder, "Gyroscope")
    tm, m = xyz(z, folder, "Magnetometer")
    tf = loc.time.values.astype(float)
    grid = np.arange(max(ta[0], ty[0], tf[0]), min(ta[-1], ty[-1], tf[-1]), 1e9 / HZ)
    d = pd.DataFrame(np.c_[block_mean(ta, a, grid), block_mean(ty, y, grid), block_mean(tm, m, grid)], columns=["ax", "ay", "az", "gx", "gy", "gz", "mx", "my", "mz"])
    d["session"] = 0
    held = np.searchsorted(tf, grid, side="right") - 1
    first = np.maximum(held, 0)
    d["gps_lat"], d["gps_lon"] = loc.latitude.values[first], loc.longitude.values[first]
    d["gps_speed"], d["gps_course"] = np.maximum(loc.speed.values[first], 0.0), np.maximum(loc.bearing.values[first], 0.0)
    d["gps_accuracy"] = loc.horizontalAccuracy.values[first]
    d["true_lat"], d["true_lon"] = np.interp(grid, tf, loc.latitude.values), np.interp(grid, tf, loc.longitude.values)
    d["true_speed"] = np.interp(grid, tf, np.maximum(loc.speed.values, 0.0))
    d["truth_ok"] = np.abs(tf[np.minimum(np.searchsorted(tf, grid), len(tf) - 1)] - grid) < 3e9
    d["true_heading"] = heading_from_track(d.true_lat.values, d.true_lon.values, d.true_speed.values)
    d["true_yaw_rate"] = np.gradient(np.unwrap(np.radians(d.true_heading.values))) * HZ
    d["real_obd"] = np.nan
    for c in d.columns:
        if d[c].dtype == np.float64 and c not in ("gps_lat", "gps_lon", "true_lat", "true_lon"):
            d[c] = d[c].astype(np.float32)
    key = f"STRIDE__City__{index}__Phone"
    d.to_pickle(f"{out}/{key}.pkl")
    return f"{key} {folder.rsplit('/', 1)[-1]:18s} {len(d) / HZ:5.0f} s, {d.true_speed.mean() * 3.6:3.0f} km/h, stopped {100 * (d.true_speed < 0.5).mean():3.0f}%"


def main():
    path, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        folders = sorted({n.rsplit("/", 1)[0] for n in z.namelist() if n.endswith("/Location.csv") and "/._" not in n and "__MACOSX" not in n})
        for index, folder in enumerate(folders):
            line = build(z, folder, index, out)
            if line:
                print(line, flush=True)


if __name__ == "__main__":
    main()
