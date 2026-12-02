"""Shared loaders for lab experiments: every dataset as 100 Hz vertical vibration and per-second speed, plus the 10 Hz drive frames."""
import glob
import io
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

T7 = "/Volumes/T7/idr_data"
FS = 100


def linear_vertical(t, a):
    """Vertical and horizontal acceleration with gravity removed, on a regular 100 Hz grid. t in seconds."""
    grid = np.arange(t[0], t[-1], 1.0 / FS)
    A = np.c_[[np.interp(grid, t, a[:, i]) for i in range(3)]].T
    gravity = pd.DataFrame(A).rolling(10 * FS, min_periods=FS, center=True).mean().bfill().ffill().values
    down = gravity / np.maximum(np.linalg.norm(gravity, axis=1, keepdims=True), 1e-6)
    linear = A - gravity
    vert = (linear * down).sum(1)
    return grid, vert, np.linalg.norm(linear - vert[:, None] * down, axis=1)


def sixphone_raw(car, env, rec, phone):
    with np.load(f"{T7}/raw100/{car}__{env}__{rec}__{phone}.npz") as z:
        return z["x"][:, 0].astype(np.float32), z["v"].astype(np.float32)


def comma_raw(chunk, date):
    """Vertical vibration and speed for one comma drive (all its minutes), read from the zip."""
    import comma_drives
    with zipfile.ZipFile(f"{T7}/comma2k19/Chunk_{chunk}.zip") as z:
        parts = [n.split("/") for n in z.namelist() if n.endswith("global_pose/frame_times") and date in n]
        root, drive = parts[0][0], parts[0][1]
        minutes = sorted(int(p[2]) for p in parts)
        run = comma_drives.minute_runs(minutes)[0]
        folders = [f"{root}/{drive}/{m}" for m in run]
        ta, a = comma_drives.read_series(z, folders, "IMU/accelerometer")
        tf, _, vel = comma_drives.read_pose(z, folders)
    grid, vert, _ = linear_vertical(ta, a)
    secs = grid[0] + np.arange(int(grid[-1] - grid[0]))
    return vert.astype(np.float32), np.interp(secs, tf, np.linalg.norm(vel, axis=1)).astype(np.float32)


def hk_raw():
    d = pd.read_csv(f"{T7}/urbannav/phone_imu_deep_urban1.csv", usecols=["%time", "field.linear_acceleration.x", "field.linear_acceleration.y", "field.linear_acceleration.z"])
    t = d["%time"].values.astype(float) / 1e9
    grid, vert, _ = linear_vertical(t - t[0], d.iloc[:, 1:].values.astype(float))
    v = pd.read_pickle(f"{T7}/urbannav/deep_drive/HK__DeepUrban__1__Xiaomi8.pkl").true_speed.values[::10]
    n = min(len(v), len(vert) // FS)
    return vert[:n * FS].astype(np.float32), v[:n].astype(np.float32)


def stride_raw(folder):
    with zipfile.ZipFile(f"{T7}/stride/road_data.zip") as z:
        d = pd.read_csv(io.BytesIO(z.read(f"{folder}/Accelerometer.csv")), usecols=["time", "x", "y", "z"]).sort_values("time")
        g = pd.read_csv(io.BytesIO(z.read(f"{folder}/Gravity.csv")), usecols=["time", "x", "y", "z"]).sort_values("time")
        loc = pd.read_csv(io.BytesIO(z.read(f"{folder}/Location.csv"))).sort_values("time")
    t = d.time.values / 1e9
    gv = np.c_[[np.interp(d.time.values, g.time.values, g[c].values) for c in "xyz"]].T
    grid, vert, _ = linear_vertical(t - t[0], d[["x", "y", "z"]].values + gv)
    secs = np.arange(int(grid[-1]))
    v = np.interp(t[0] + secs, loc.time.values / 1e9, np.maximum(loc.speed.values, 0))
    return vert.astype(np.float32), v.astype(np.float32)
