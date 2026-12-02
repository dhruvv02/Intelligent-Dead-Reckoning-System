"""Per-second features for own-car learning on comma2k19: the system's features plus vibration above 5 Hz.
Only the 100 Hz accelerometer gives vibration here, because the gyro is logged at 10 Hz, so the rotation bands stay empty.

usage: python3 comma_hirate.py /Volumes/T7/idr_data/comma2k19/Chunk_1.zip /Volumes/T7/idr_data/comma_drives /Volumes/T7/idr_data/comma_hirate
"""
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import comma_drives  # noqa: E402
import hirate_data  # noqa: E402

FS = 100


def build_drive(z, root, drive, minutes, drives_dir, out):
    car, date = drive.split("|")
    key = f"comma_{car[:8]}__highway__{date}__EON"
    d = pd.read_pickle(f"{drives_dir}/{key}.pkl")
    F = hirate_data.legacy.ai_features(d[["ax", "ay", "az", "gx", "gy", "gz"]])
    vertical, horizontal = [], []
    for r in comma_drives.minute_runs(minutes):
        ta, a = comma_drives.read_series(z, [f"{root}/{drive}/{m}" for m in r], "IMU/accelerometer")
        grid = np.arange(ta[0], ta[-1], 1.0 / FS)
        A = np.c_[[np.interp(grid, ta, a[:, i]) for i in range(3)]].T
        gravity = pd.DataFrame(A).rolling(10 * FS, min_periods=FS).mean().bfill().values
        down = gravity / np.maximum(np.linalg.norm(gravity, axis=1, keepdims=True), 1e-6)
        linear = A - gravity
        v = (linear * down).sum(1)
        vertical.append(v)
        horizontal.append(np.linalg.norm(linear - v[:, None] * down, axis=1))
    vertical, horizontal = np.concatenate(vertical), np.concatenate(horizontal)
    n = min(len(F), len(vertical) // FS)
    seconds = np.arange(n, dtype=float)
    B = np.hstack([hirate_data.band_features(s, FS, seconds) for s in (vertical, horizontal)])
    B = np.hstack([B, np.full((n, B.shape[1] // 2), np.nan, dtype=np.float32)])   # no rotation bands: gyro is 10 Hz
    np.savez(f"{out}/{key}.npz", F=F[:n], B=B, v=d.true_speed.values[::10][:n])
    return f"{key} {n} s, {np.isfinite(B).all(0).sum()} full vibration columns"


def main():
    path, drives_dir, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        parts = [n.split("/") for n in z.namelist() if n.endswith("global_pose/frame_times")]
        drives = {}
        for p in parts:
            drives.setdefault(p[1], []).append(int(p[2]))
        for drive, minutes in sorted(drives.items()):
            print(build_drive(z, parts[0][0], drive, sorted(minutes), drives_dir, out), flush=True)


if __name__ == "__main__":
    main()
