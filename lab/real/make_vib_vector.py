"""A short stretch of a real ride with Python's vibration features, to check the phone's code. usage: python3 make_vib_vector.py DRIVE OUT.bin.gz"""
import gzip
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import vibration

d = pd.read_csv(sys.argv[1] + "/TotalAcceleration.csv").dropna().drop_duplicates("time").sort_values("time")
t = d.time.values.astype(np.int64)
start = t[0] + 200_000_000_000
keep = (t >= start) & (t < start + 16_000_000_000)
t, a = t[keep], d[["x", "y", "z"]].values[keep].astype(np.float32).astype(float)
ts = (t - t[0]) / 1e9
ends = [11.0, 12.0, 13.0, 14.0, 15.0, 15.5]
out = struct.pack("<ii", len(t), len(ends))
out += np.asarray(t, "<i8").tobytes() + np.asarray(a, "<f4").tobytes()
for e in ends:
    spectrum = np.zeros((2, vibration.BINS), np.float32)
    f = vibration.second_features(ts, a, e, spectrum)
    out += struct.pack("<q", int(t[0] + e * 1e9)) + np.asarray(f, "<f4").tobytes() + spectrum.astype("<f4").tobytes()
gzip.open(sys.argv[2], "wb").write(out)
print(len(t), "samples", round(len(out) / 1e3), "kB raw")
