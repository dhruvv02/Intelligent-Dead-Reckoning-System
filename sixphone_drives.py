"""Turns six-phone recordings into the v10 system's 10 Hz input, using each phone's real GPS log.
Motion sensors are averaged to 10 Hz, GPS is held between fixes, and truth comes from the RTK receiver.
Mi 15 is skipped because its GPS logs are empty.

usage: python3 -I sixphone_drives.py /Volumes/T7/idr_data /Volumes/T7/idr_data/drives10hz
"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

PHONES = ("iPhone_8_Plus", "iPhone_15_Pro_Max", "Galaxy_S10", "Galaxy_Z_Fold5", "Mi_11")
HZ = 10


def read_xyz(path):
    d = pd.read_csv(path, usecols=["time", "x", "y", "z"]).dropna().drop_duplicates("time").sort_values("time")
    return d["time"].values.astype(float), d[["x", "y", "z"]].values.astype(float)


def block_mean(times, values, grid):
    """Mean of each sensor in the 0.1 s before every grid row, as a high-rate input is averaged in v10."""
    rows = np.clip(np.searchsorted(grid, times, side="left"), 0, len(grid) - 1)
    out = np.full((len(grid), 3), np.nan)
    count = np.bincount(rows, minlength=len(grid)).astype(float)
    for i in range(3):
        total = np.bincount(rows, weights=values[:, i], minlength=len(grid))
        out[:, i] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return pd.DataFrame(out).interpolate(limit=20).ffill().bfill().values


def heading_from_track(lat, lon, speed):
    """Direction of travel from the RTK track, held while the car is nearly stopped."""
    kx = 111320.0 * np.cos(np.radians(np.nanmedian(lat)))
    dx, dy = np.gradient(lon) * kx, np.gradient(lat) * 111320.0
    h = np.arctan2(pd.Series(dx).rolling(5, center=True, min_periods=1).mean(), pd.Series(dy).rolling(5, center=True, min_periods=1).mean())
    h = pd.Series(np.where(speed > 1.5, np.degrees(h), np.nan)).ffill().bfill().values
    return h % 360


def build(args):
    recording, phone, out = args
    key = "__".join(recording.rstrip("/").split("/")[-3:]) + "__" + phone
    target = f"{out}/{key}.pkl"
    if os.path.exists(target):
        return key + " already built"
    folder = f"{recording}/{phone}"
    if phone.startswith("iPhone"):
        ta, a = read_xyz(f"{folder}/Accelerometer.csv")
        tg, g = read_xyz(f"{folder}/Gravity.csv")
        a = a + np.c_[[np.interp(ta, tg, g[:, i]) for i in range(3)]].T
    else:
        ta, a = read_xyz(f"{folder}/TotalAcceleration.csv")
    ty, y = read_xyz(f"{folder}/Gyroscope.csv")
    tm, m = read_xyz(f"{folder}/Magnetometer.csv")
    t0, t1 = max(ta[0], ty[0]), min(ta[-1], ty[-1])
    grid = np.arange(t0, t1, 1e9 / HZ)
    d = pd.DataFrame(np.c_[block_mean(ta, a, grid), block_mean(ty, y, grid), block_mean(tm, m, grid)], columns=["ax", "ay", "az", "gx", "gy", "gz", "mx", "my", "mz"])
    d["session"] = 0
    loc = pd.read_csv(f"{folder}/Location.csv").sort_values("time")
    loc = loc[(loc.time >= t0 - 5e9) & (loc.latitude != 0)]
    held = np.searchsorted(loc.time.values, grid, side="right") - 1
    for name, column, empty in (("gps_lat", "latitude", 0.0), ("gps_lon", "longitude", 0.0), ("gps_speed", "speed", 0.0), ("gps_accuracy", "horizontalAccuracy", 999.0), ("gps_course", "bearing", 0.0)):
        values = loc[column].values.astype(float)
        if name in ("gps_speed", "gps_course"):                # iPhones report -1 when unknown
            values = np.maximum(values, 0.0)
        d[name] = np.where(held >= 0, values[np.maximum(held, 0)], empty)
    truth = pd.read_csv(sorted(glob.glob(f"{recording}/Ground_Truth/*truth_RTK.csv"))[0], usecols=["time_unix_ns", "speed_kmh", "obd_speed_kmh", "latitude_deg", "longitude_deg"], low_memory=False)
    ok = truth.speed_kmh.notna().values & truth.latitude_deg.notna().values
    tt = truth.time_unix_ns.values[ok].astype(float)
    d["true_speed"] = np.interp(grid, tt, truth.speed_kmh.values[ok] / 3.6)
    d["true_lat"], d["true_lon"] = np.interp(grid, tt, truth.latitude_deg.values[ok]), np.interp(grid, tt, truth.longitude_deg.values[ok])
    near = np.minimum(np.searchsorted(tt, grid), len(tt) - 1)
    d["truth_ok"] = np.abs(tt[near] - grid) < 3e9              # interpolated across a gap: not used to judge results
    d["true_heading"] = heading_from_track(d.true_lat.values, d.true_lon.values, d.true_speed.values)
    d["true_yaw_rate"] = np.gradient(np.unwrap(np.radians(d.true_heading.values))) * HZ
    o = truth.obd_speed_kmh.notna().values
    d["real_obd"] = np.interp(grid, truth.time_unix_ns.values[o].astype(float), truth.obd_speed_kmh.values[o] / 3.6) if o.any() else np.nan
    for c in d.columns:
        if d[c].dtype == np.float64 and c not in ("gps_lat", "gps_lon", "true_lat", "true_lon"):
            d[c] = d[c].astype(np.float32)
    d.to_pickle(target)
    fixes = int((d.gps_lat.diff().abs() + d.gps_lon.diff().abs() > 0).sum())
    return f"{key} {len(d) / 10:.0f} s, GPS {fixes / max(len(d) / 10, 1):.2f} fixes/s, truth usable {100 * d.truth_ok.mean():.0f}%, GPS vs RTK {np.nanmedian(111320 * np.hypot(d.gps_lat - d.true_lat, (d.gps_lon - d.true_lon) * np.cos(np.radians(d.true_lat))))[()]:.1f} m"


def main():
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    recordings = sorted(glob.glob(f"{root}/VW_*/*/recording_*"))
    limit = sys.argv[3:]                                       # optional: only recordings containing this text
    if limit:
        recordings = [r for r in recordings if limit[0] in r]
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(build, [(r, p, out) for r in recordings for p in PHONES]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
