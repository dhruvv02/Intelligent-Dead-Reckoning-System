"""Turns RoadSens-4M (Rajshahi, Bangladesh; Toyota car, Galaxy S24 on the windscreen; CC BY 4.0) into the system's 10 Hz input.
The published files hold position already interpolated to 100 Hz, with no fixes, GPS speed, course or accuracy. So truth comes from
that track and GPS is simulated from it: one fix per second with 3 m noise, as for the Hong Kong data. There is no independent truth.

usage: python3 -I roadsens_drives.py /Volumes/T7/idr_data/roadsens4m/extracted /Volumes/T7/idr_data/roadsens_drives
"""
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sixphone_drives import block_mean, heading_from_track  # noqa: E402

HZ = 10
NEEDED = {"seconds_elapsed", "location_latitude", "location_longitude", "totalAcceleration_x", "gyroscope_x", "magnetometer_x"}
MIN_SECONDS = 45


def build(path, out):
    d0 = pd.read_csv(path, low_memory=False)
    if not NEEDED <= set(d0.columns):
        return None
    t = d0.seconds_elapsed.values.astype(float)
    if t[-1] - t[0] < MIN_SECONDS:
        return None
    grid = np.arange(t[0], t[-1], 1.0 / HZ)
    frame = lambda stem: block_mean(t, d0[[f"{stem}_x", f"{stem}_y", f"{stem}_z"]].values.astype(float), grid)
    d = pd.DataFrame(np.c_[frame("totalAcceleration"), frame("gyroscope"), frame("magnetometer")], columns=["ax", "ay", "az", "gx", "gy", "gz", "mx", "my", "mz"])
    ok = np.isfinite(d0.location_latitude.values) & np.isfinite(d0.location_longitude.values)
    lat, lon = np.interp(grid, t[ok], d0.location_latitude.values[ok]), np.interp(grid, t[ok], d0.location_longitude.values[ok])
    k = 111320.0 * np.cos(np.radians(np.median(lat)))
    second = (grid - grid[0]).astype(int)
    row = np.r_[True, second[1:] != second[:-1]].nonzero()[0]               # one row per second
    dist = np.hypot(np.diff(lat[row]) * 111320.0, np.diff(lon[row]) * k)
    speed = pd.Series(np.r_[dist[0], dist]).rolling(3, center=True, min_periods=1).mean().values   # m/s
    d["session"] = 0
    d["true_lat"], d["true_lon"] = lat, lon
    d["true_speed"] = np.interp(grid, grid[row], speed)
    d["truth_ok"] = True
    d["true_heading"] = heading_from_track(lat, lon, d.true_speed.values)
    d["true_yaw_rate"] = np.gradient(np.unwrap(np.radians(d.true_heading.values))) * HZ
    number = re.match(r"(\d+)", os.path.basename(path)).group(1)
    rng = np.random.default_rng(int(number))
    held = np.searchsorted(row, np.arange(len(grid)), side="right") - 1
    d["gps_lat"] = (lat[row] + rng.normal(0, 3 / 111320.0, len(row)))[held]
    d["gps_lon"] = (lon[row] + rng.normal(0, 3 / k, len(row)))[held]
    d["gps_speed"], d["gps_course"] = d.true_speed.values[row][held], d.true_heading.values[row][held]
    d["gps_accuracy"] = 5.0
    d["real_obd"] = np.nan
    for c in d.columns:
        if d[c].dtype == np.float64 and c not in ("gps_lat", "gps_lon", "true_lat", "true_lon"):
            d[c] = d[c].astype(np.float32)
    key = f"RS__City__{number}__S24"
    d.to_pickle(f"{out}/{key}.pkl")
    return key, len(d) / HZ, d.true_speed.sum() / HZ / 1000


def main():
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    paths = [p for p in glob.glob(f"{root}/Combined__*/*.csv") if "/._" not in p]
    done = [r for r in (build(p, out) for p in sorted(paths)) if r]
    print(len(done), "sessions,", round(sum(r[1] for r in done) / 3600, 2), "h,", round(sum(r[2] for r in done), 1), "km; over 240 s:", sum(r[1] > 240 for r in done))


if __name__ == "__main__":
    main()
