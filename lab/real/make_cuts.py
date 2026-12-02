"""Lists simulated GPS cuts inside stretches where GPS was really on, so each second has a real position to score against. usage: python3 make_cuts.py DRIVES_FOLDER OUT.txt"""
import glob
import os
import sys

import numpy as np
import pandas as pd

out = []
for folder in sorted(glob.glob(sys.argv[1] + "/drive-*")):
    name = os.path.basename(folder)
    G = pd.read_csv(f"{folder}/Location.csv").sort_values("time")
    t0 = pd.read_csv(f"{folder}/TotalAcceleration.csv", usecols=["time"], nrows=1).time[0]
    t = (G.time.values - t0) / 1e9
    edges = np.r_[0, np.where(np.diff(t) > 3)[0] + 1, len(t)]
    for a, b in zip(edges[:-1], edges[1:]):
        start, end = t[a] + 6, t[b - 1]                    # let the filter settle after a gap
        for length in (15, 30):
            for s in np.arange(start, end - length, 10.0):
                out.append(f"{name} {s:.0f} {length}")
open(sys.argv[2], "w").write("\n".join(out) + "\n")
print(len(out), "cuts")
