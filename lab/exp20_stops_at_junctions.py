"""Experiment 20, sample only. Do cars stop near junctions? Distance from each real stop to the nearest map junction, against the same for ordinary driving.
A strong difference would let a detected stop act as a rough position fix along the road."""
import glob
import os

import common
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

C = common.T7
SETS = {"six urban": (f"{C}/drives10hz/VW_*Urban_Road__recording_*__Mi_11.pkl", f"{C}/maps"), "six expressway": (f"{C}/drives10hz/VW_*Expressway__recording_*__Mi_11.pkl", f"{C}/maps"), "Hong Kong": (f"{C}/urbannav/deep_drive/HK*.pkl", f"{C}/urbannav/deep_maps"), "STRIDE": (f"{C}/stride_drives/[!.]*.pkl", f"{C}/stride_maps"), "comma": (f"{C}/comma_drives_c3/[!.]*.pkl", f"{C}/comma_maps")}
R = []
for group, (pattern, maps) in SETS.items():
    for p in sorted(glob.glob(pattern)):
        key = os.path.basename(p)[:-4]
        rec = key.rsplit("__", 1)[0]
        path = f"{maps}/{rec}.graphml"
        if not os.path.exists(path):
            continue
        d = pd.read_pickle(p)
        G = nx.read_graphml(path, force_multigraph=True)
        U = nx.Graph(G)
        lat0 = float(d.true_lat.median())
        k = 111320 * np.cos(np.radians(lat0))
        junction = [(float(a["x"]) * k, float(a["y"]) * 111320) for n, a in G.nodes(data=True) if U.degree(n) >= 3 and "x" in a]
        if len(junction) < 3:
            continue
        tree = cKDTree(junction)
        v = d.true_speed.values[::10].astype(float)
        x, y = d.true_lon.values[::10] * k, d.true_lat.values[::10] * 111320
        on = v < 0.3
        edges = np.diff(np.r_[0, on.astype(int), 0])
        for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            if e - s < 3 or s == 0:
                continue
            R.append(dict(group=group, kind="stop", dist=tree.query([x[s], y[s]])[0], secs=e - s))
        moving = np.where(v > 3)[0][::20]
        for i in moving:
            R.append(dict(group=group, kind="driving", dist=tree.query([x[i], y[i]])[0], secs=0))
r = pd.DataFrame(R)
pd.set_option("display.width", 150)
t = r.groupby(["group", "kind"], sort=False).dist.agg(n="size", median="median", within15=lambda d: 100 * (d < 15).mean(), within30=lambda d: 100 * (d < 30).mean(), within50=lambda d: 100 * (d < 50).mean(), within100=lambda d: 100 * (d < 100).mean())
print(t.round(1).to_string())
s = r[(r.kind == "stop") & (r.secs >= 10)]
print("\nstops of 10 s or more:")
print(s.groupby("group", sort=False).dist.agg(n="size", median="median", within30=lambda d: 100 * (d < 30).mean(), within50=lambda d: 100 * (d < 50).mean()).round(1).to_string())
