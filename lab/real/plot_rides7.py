"""Pictures of the 7 Nov rides (app 1.3): the ride's GPS track, and for each GPS loss the real path (blue) against the app's live estimate (orange),
numbered, with the error at GPS return. Roads behind come from the Haryana-UP app's display tiles. One PNG per ride.
usage: python3 plot_rides7.py RIDES_DIR SCORES_CSV TILES_DIR OUT_DIR"""
import glob
import json
import math
import os
import struct
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

rides, scores, tiles, out = sys.argv[1:5]
S = pd.read_csv(scores)


def varints(b, off, n):
    out = []
    for _ in range(n):
        v = s = 0
        while True:
            x = b[off]; off += 1; v |= (x & 127) << s; s += 7
            if x < 128:
                break
        out.append(v)
    return out, off


def read_tile(path, box):
    b = open(path, "rb").read()
    edges = struct.unpack_from("<i", b, 8)[0]
    off, cls, cnt = 20, [], []
    for _ in range(edges):
        off += 8; cls.append(b[off]); off += 6
        (k,), off = varints(b, off, 1); cnt.append(k)
    lines, la, lo = [], 0, 0
    for c, k in zip(cls, cnt):
        z, off = varints(b, off, 2 * k)
        d = [(v >> 1) ^ -(v & 1) for v in z]
        lat = np.cumsum(d[0::2]) + la; lon = np.cumsum(d[1::2]) + lo
        la, lo = int(lat[-1]), int(lon[-1])
        lat, lon = lat * 1e-7, lon * 1e-7
        if ((lat >= box[0]) & (lat <= box[1]) & (lon >= box[2]) & (lon <= box[3])).any():
            lines.append((c, lat, lon))
    return lines


def dist(a, b, c, d):
    return float(np.hypot((a - c) * 111320, (b - d) * 111320 * np.cos(np.radians(c))))


for folder in sorted(glob.glob(f"{rides}/drive-*")):
    name = os.path.basename(folder)[len("drive-"):]
    meta = json.load(open(f"{folder}/Metadata.json"))
    G = pd.read_csv(f"{folder}/Location.csv").sort_values("time")
    G["s"] = (G.time - meta["started_elapsed_ns"]) / 1e9
    L = pd.read_csv(f"{folder}/LiveLog.csv")
    q = S[S.ride == name[-8:]].dropna(subset=["err"])
    pad = 0.004
    box = (G.latitude.min() - pad, G.latitude.max() + pad, G.longitude.min() - pad, G.longitude.max() + pad)
    fig, ax = plt.subplots(figsize=(12, 12 * (box[1] - box[0]) / ((box[3] - box[2]) * math.cos(math.radians(box[0]))) if box[3] > box[2] else 12))
    for i in range(int(math.floor(box[0] * 10)), int(math.floor(box[1] * 10)) + 1):
        for j in range(int(math.floor(box[2] * 10)), int(math.floor(box[3] * 10)) + 1):
            p = f"{tiles}/{i}_{j}.bin"
            if os.path.exists(p):
                for c, la, lo in read_tile(p, box):
                    major = c >= 14 or c in (10, 15, 18)
                    ax.plot(lo, la, color="#E3B261" if major else ("#C9C9C9" if c not in (1, 2, 3) else "#E2D6C2"), lw=1.6 if major else 0.6, zorder=1)
    ax.plot(G.longitude, G.latitude, color="#9AA4AE", lw=1.2, zorder=2, label="GPS track (whole ride)")
    dr = L.status.astype(str).str.startswith("DR").values
    i = k = 0
    for _, r in q.sort_values("start").iterrows():
        a, b = r.start, r.start + r.sec
        g = G[(G.s >= a - 1) & (G.s <= b)]
        w = L[(L.second >= a) & (L.second < b) & dr[:len(L)][L.index.isin(L.index)]].dropna(subset=["est_lat"]) if len(L) else L
        w = L[(L.second >= a) & (L.second < b)].dropna(subset=["est_lat"])
        w = w[w.status.astype(str).str.startswith("DR")]
        if len(g) > 1:
            ax.plot(g.longitude, g.latitude, color="#1C6DD0", lw=3.2, zorder=3, label="real path in a GPS loss" if k == 0 else None)
        if len(w) > 1:
            ax.plot(w.est_lon, w.est_lat, color="#E8590C", lw=2.4, zorder=4, label="app's estimate in the loss" if k == 0 else None)
            pct = 100 * r.err / r.dist if r.dist >= 20 else float("nan")
            good = r.err <= 30 or (pct == pct and pct < 10)
            ax.annotate(f"{k + 1}: {r.err:.0f} m", (w.est_lon.iloc[-1], w.est_lat.iloc[-1]), xytext=(4, 4), textcoords="offset points", fontsize=9,
                        color="#2B8A3E" if good else "#C92A2A", weight="bold", zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
        k += 1
    tot = 100 * q.err.sum() / q.dist.sum() if len(q) else float("nan")
    plain = 100 * q.plain.sum() / q.dist.sum() if len(q) else float("nan")
    gyro = "Gyroscope.csv" in os.listdir(folder)
    ax.set_title(f"Ride {name} - {meta.get('model')}{'' if gyro else ' (no gyroscope)'} - {meta['seconds'] / 60:.0f} min, {meta['gps_distance_m'] / 1000:.1f} km\n"
                 f"{len(q)} GPS losses: total error {tot:.1f}% (plain phone {plain:.1f}%), median {q.err.median():.0f} m, under 10% in {int(((100 * q.err / q.dist) < 10).sum())}", fontsize=12)
    ax.set_xlim(box[2], box[3]); ax.set_ylim(box[0], box[1]); ax.set_aspect(1 / math.cos(math.radians(box[0])))
    ax.set_xticks([]); ax.set_yticks([]); ax.legend(loc="lower left", fontsize=10)
    plt.tight_layout(); plt.savefig(f"{out}/IDR_Ride_{name}.png", dpi=90); plt.close()
    print("saved", name)
