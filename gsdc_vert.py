"""100 Hz vertical vibration for each GSDC trace, for the wheel-rotation tracker, saved where test_sixphone_nav.py looks (other_vert/KEY.npy).
Aligned to the start of the 10 Hz drive file made by gsdc_drives.py. usage: python3 -I gsdc_vert.py ROOT DRIVES OUT"""
import glob
import os
import sys

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab")]
import numpy as np
import pandas as pd

import common
import gsdc_drives as G

root, drives, out = sys.argv[1:4]
for path in sorted(glob.glob(f"{drives}/GSDC__*.pkl")):
    key = os.path.basename(path)[:-4]
    _, _, course, phone = key.split("__")
    folder = f"{root}/train/{course}/{phone}"
    I = pd.read_csv(f"{folder}/device_imu.csv")
    ta, a = G.imu(I, "UncalAccel")
    tg, _ = G.imu(I, "UncalGyro")
    gt = pd.read_csv(f"{folder}/ground_truth.csv")
    gn = pd.read_csv(f"{folder}/device_gnss.csv", usecols=["utcTimeMillis", "WlsPositionXEcefMeters"]).dropna()
    start = max(ta[0], tg[0], gt.UnixTimeMillis.min() * 1e6, gn.utcTimeMillis.min() * 1e6)     # the same grid start as gsdc_drives.py
    keep = ta >= start
    grid, vert, _ = common.linear_vertical((ta[keep] - start) / 1e9, a[keep])
    np.save(f"{out}/{key}.npy", vert.astype(np.float32))
    print(key, len(vert) / 100 / 60, "min", flush=True)
