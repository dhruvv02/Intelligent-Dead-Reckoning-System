"""Own-car features for Hong Kong and STRIDE: the system's features plus vibration bands from the vertical channel. usage: python3 lab/other_hirate.py"""
import glob
import os

import common
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import hirate_data

OUT = f"{common.T7}/other_hirate"
os.makedirs(OUT, exist_ok=True)
paths = glob.glob(f"{common.T7}/stride_drives/[!.]*.pkl") + glob.glob(f"{common.T7}/urbannav/deep_drive/[!.]*.pkl") + glob.glob(f"{common.T7}/roadsens_drives/[!.]*.pkl")
for p in paths:
    key = os.path.basename(p)[:-4]
    vert = np.load(f"{common.T7}/other_vert/{key}.npy")
    d = pd.read_pickle(p)
    F = hirate_data.legacy.ai_features(d[["ax", "ay", "az", "gx", "gy", "gz"]])
    n = min(len(F), len(vert) // 100)
    B = hirate_data.band_features(vert, 100, np.arange(n, dtype=float))
    np.savez(f"{OUT}/{key}.npz", F=F[:n], B=B, v=d.true_speed.values[::10][:n])
print(len(paths), "files")
