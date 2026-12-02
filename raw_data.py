"""Converts the raw phone sensors on the T7 to compact 100 Hz arrays for the waveform model.
Android motion is averaged from about 400 Hz down to 100 Hz; iPhones already record at 100 Hz. Four channels that do not
depend on how the phone is mounted: vertical and horizontal acceleration, yaw rate and the remaining rotation.

usage: python3 -I raw_data.py /Volumes/T7/idr_data /Volumes/T7/idr_data/raw100
"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

PHONES = ("iPhone_8_Plus", "iPhone_15_Pro_Max", "Galaxy_S10", "Galaxy_Z_Fold5", "Mi_11", "Mi_15")
FS = 100


def read_xyz(path):
    d = pd.read_csv(path, usecols=["time", "x", "y", "z"]).dropna().drop_duplicates("time").sort_values("time")
    return d["time"].values.astype(float), d[["x", "y", "z"]].values.astype(np.float64)


def block_mean(times, values, grid):
    rows = np.clip(np.searchsorted(grid, times, side="left"), 0, len(grid) - 1)
    count = np.bincount(rows, minlength=len(grid)).astype(float)
    out = np.column_stack([np.bincount(rows, weights=values[:, i], minlength=len(grid)) / np.maximum(count, 1) for i in range(3)])
    out[count == 0] = np.nan
    return pd.DataFrame(out).interpolate(limit=20).ffill().bfill().values


def build(args):
    recording, phone, out = args
    key = "__".join(recording.rstrip("/").split("/")[-3:]) + "__" + phone
    target = f"{out}/{key}.npz"
    if os.path.exists(target):
        return key + " already built"
    folder = f"{recording}/{phone}"
    if phone.startswith("iPhone"):
        ta, a = read_xyz(f"{folder}/Accelerometer.csv")
        tg, g = read_xyz(f"{folder}/Gravity.csv")
        a = a + np.column_stack([np.interp(ta, tg, g[:, i]) for i in range(3)])
    else:
        ta, a = read_xyz(f"{folder}/TotalAcceleration.csv")
    ty, y = read_xyz(f"{folder}/Gyroscope.csv")
    t0, t1 = max(ta[0], ty[0]), min(ta[-1], ty[-1])
    grid = np.arange(t0, t1, 1e9 / FS)
    A, Y = block_mean(ta, a, grid), block_mean(ty, y, grid)
    del a, y
    gravity = pd.DataFrame(A).rolling(10 * FS, min_periods=FS).mean().bfill().values   # past only, as in the 10 Hz system
    down = gravity / np.maximum(np.linalg.norm(gravity, axis=1, keepdims=True), 1e-6)
    linear = A - gravity
    vertical = (linear * down).sum(1)
    horizontal = np.linalg.norm(linear - vertical[:, None] * down, axis=1)
    yaw = (Y * down).sum(1)
    roll_pitch = np.linalg.norm(Y - yaw[:, None] * down, axis=1)
    truth = pd.read_csv(sorted(glob.glob(f"{recording}/Ground_Truth/*truth_RTK.csv"))[0], usecols=["time_unix_ns", "speed_kmh"], low_memory=False)
    ok = truth.speed_kmh.notna().values
    tt = truth.time_unix_ns.values[ok].astype(float)
    seconds = np.arange(0, len(grid) // FS)
    when = t0 + seconds * 1e9
    v = np.interp(when, tt, truth.speed_kmh.values[ok] / 3.6).astype(np.float32)
    v[np.abs(tt[np.minimum(np.searchsorted(tt, when), len(tt) - 1)] - when) > 3e9] = np.nan
    signals = np.column_stack([vertical, horizontal, yaw, roll_pitch]).astype(np.float32)
    np.savez(target, x=signals, v=v)
    return f"{key} {len(v)} s, sd vertical {vertical.std():.2f} horizontal {horizontal.std():.2f}, truth missing {100 * np.isnan(v).mean():.0f}%"


def main():
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    recordings = sorted(glob.glob(f"{root}/VW_*/*/recording_*"))
    with ProcessPoolExecutor(5) as pool:
        for line in pool.map(build, [(r, p, out) for r in recordings for p in PHONES]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
