"""Per-second data from the real rides, using the full sensor rate: the system's 89 features, vibration bands up to 250 Hz, and GPS speed where a fix is close. usage: python3 speed_data.py ALL_RIDES_FOLDER OUT.pkl"""
import glob
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(os.path.dirname(HERE))]
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

from idr.features import ai_features
sys.path.insert(0, HERE)
import vibration

def read(path, cols=("x", "y", "z")):
    d = pd.read_csv(path, usecols=["time", *cols]).dropna().drop_duplicates("time").sort_values("time")
    return d.time.values.astype(np.int64), d[list(cols)].values.astype(float)


def block_mean(t, v, grid):
    rows = np.clip(np.searchsorted(grid, t, side="left"), 0, len(grid) - 1)
    count = np.bincount(rows, minlength=len(grid)).astype(float)
    out = np.c_[[np.bincount(rows, weights=v[:, i], minlength=len(grid)) / np.maximum(count, 1) for i in range(v.shape[1])]].T
    out[count == 0] = np.nan
    return pd.DataFrame(out).ffill().bfill().values


def ride(folder):
    meta = json.load(open(f"{folder}/Metadata.json"))
    ta, a = read(f"{folder}/TotalAcceleration.csv")
    ty, y = read(f"{folder}/Gyroscope.csv")
    G = pd.read_csv(f"{folder}/Location.csv").sort_values("time").reset_index(drop=True)
    t0 = max(ta[0], ty[0])
    t1 = min(ta[-1], ty[-1])
    grid = np.arange(t0, t1, 100_000_000, dtype=np.int64)
    A10, Y10 = block_mean(ta, a, grid), block_mean(ty, y, grid)
    F = ai_features(A10, Y10)
    n = len(F)
    seconds = (t0 + np.arange(n) * 1_000_000_000 - t0) / 1e9
    fix_t = (G.time.values - t0) / 1e9
    near = np.abs(fix_t[np.clip(np.searchsorted(fix_t, seconds), 0, len(fix_t) - 1)] - seconds)
    v = np.interp(seconds, fix_t, np.maximum(G.speed.values, 0))
    v[near > 1.2] = np.nan
    fs = (len(ta) - 1) / ((ta[-1] - ta[0]) / 1e9)
    tas = (ta - t0) / 1e9
    H = np.full((n, len(vibration.NAMES)), np.nan, dtype=np.float32)
    S = np.zeros((n, 2, vibration.BINS), np.float32)
    for s in range(n):
        f = vibration.second_features(tas, a, float(s), S[s])
        if f is not None:
            H[s] = f
    Ar = a
    return dict(name=os.path.basename(folder), acc10=A10.astype(np.float32), gyro10=Y10.astype(np.float32), F=F.values.astype(np.float32), columns=list(F.columns), H=H, S=S, v=v, accel_rms=float(np.std(np.linalg.norm(Ar, axis=1))), up=np.nanmean(Ar, axis=0).round(2).tolist(), fs=fs, seconds=n)


if __name__ == "__main__":
    folders = sorted(glob.glob(sys.argv[1] + "/drive-*"))
    with ProcessPoolExecutor(5) as pool:
        out = list(pool.map(ride, folders))
    pickle.dump(out, open(sys.argv[2], "wb"))
    for r in out:
        print(r["name"][-8:], "s", r["seconds"], "with GPS", int(np.isfinite(r["v"]).sum()), "mean km/h", round(float(np.nanmean(r["v"]) * 3.6), 1), "vib rms", round(r["accel_rms"], 2), "gravity", r["up"], "Hz", round(r["fs"]))
