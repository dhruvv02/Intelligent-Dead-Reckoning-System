"""Vertical vibration at 100 Hz for Hong Kong, STRIDE and RoadSens, lined up with their 10 Hz frames. usage: python3 lab/other_vibration.py"""
import glob
import io
import os
import zipfile

import common
import numpy as np
import pandas as pd

OUT = f"{common.T7}/other_vert"
os.makedirs(OUT, exist_ok=True)
vert, _ = common.hk_raw()
np.save(f"{OUT}/HK__DeepUrban__1__Xiaomi8.npy", vert)
with zipfile.ZipFile(f"{common.T7}/stride/road_data.zip") as z:
    folders = sorted({n.rsplit("/", 1)[0] for n in z.namelist() if n.endswith("/Location.csv") and "/._" not in n and "__MACOSX" not in n})
for i, folder in enumerate(folders):
    key = f"STRIDE__City__{i}__Phone"
    if os.path.exists(f"{common.T7}/stride_drives/{key}.pkl"):
        np.save(f"{OUT}/{key}.npy", common.stride_raw(folder)[0])
for p in glob.glob(f"{common.T7}/roadsens4m/extracted/Combined__*/*.csv"):
    if "/._" in p:
        continue
    number = os.path.basename(p).split(".")[0].split(" ")[0]
    key = f"RS__City__{number}__S24"
    if os.path.exists(f"{common.T7}/roadsens_drives/{key}.pkl"):
        d = pd.read_csv(p, low_memory=False)
        _, v, _ = common.linear_vertical(d.seconds_elapsed.values.astype(float), d[["totalAcceleration_x", "totalAcceleration_y", "totalAcceleration_z"]].values.astype(float))
        np.save(f"{OUT}/{key}.npy", v.astype(np.float32))
print(len(glob.glob(f"{OUT}/[!.]*.npy")), "files")
