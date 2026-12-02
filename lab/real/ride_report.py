"""One results picture for a recorded ride, from a replay through the phone's code: the path on the road map, speed against GPS, and each GPS loss scored when GPS came back.
usage: python3 ride_report.py DRIVE_FOLDER REPLAY_PLAIN.csv ROADS.bin OUT.png"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

import roadmap

folder, replay, roads_file, out = sys.argv[1:5]
GPS, MODEL, ROAD, INK, MUTED = "#1864ab", "#e8590c", "#c9cfd6", "#10151c", "#5c6670"
R = pd.read_csv(replay)
G = pd.read_csv(f"{folder}/Location.csv").sort_values("time").reset_index(drop=True)
meta = json.load(open(f"{folder}/Metadata.json"))
t0 = pd.read_csv(f"{folder}/TotalAcceleration.csv", usecols=["time"], nrows=1).time[0]
t = (G.time.values - t0) / 1e9
rows = []
for i in np.where(np.diff(t) > 5)[0]:
    a, b, ta, tb = G.iloc[i], G.iloc[i + 1], t[i], t[i + 1]
    W = R[(R.second > ta) & (R.second <= tb)]
    if not len(W):
        continue
    e = W.iloc[-1]
    err = float(np.hypot((e.lat - b.latitude) * 111320, (e.lon - b.longitude) * 111320 * np.cos(np.radians(b.latitude))))
    rows.append(dict(start=ta, seconds=tb - ta, distance=W.speed.fillna(0).sum(), error=err, W=W))
fig = plt.figure(figsize=(13, 8.6), dpi=130)
fig.patch.set_facecolor("white")
g = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], height_ratios=[1.45, 1], left=.045, right=.975, top=.87, bottom=.075, hspace=.28, wspace=.13)
ax = fig.add_subplot(g[:, 0])
lat, lon = G.latitude.values, G.longitude.values
m = 0.0015
la0, la1, lo0, lo1 = lat.min() - m, lat.max() + m, lon.min() - m, lon.max() + m
roads = roadmap.read(roads_file)
ax.add_collection(LineCollection([r[:, ::-1] for r in roads if r[:, 0].max() > la0 and r[:, 0].min() < la1 and r[:, 1].max() > lo0 and r[:, 1].min() < lo1], colors=ROAD, linewidths=1.8, zorder=1))
ax.plot(lon, lat, ".", c=GPS, ms=3.5, zorder=3)
for k, r in enumerate(rows):
    ax.plot(r["W"].lon, r["W"].lat, c=MODEL, lw=2.4, zorder=4)
    e = r["W"].iloc[-1]
    ax.annotate(str(k + 1), (e.lon, e.lat), xytext=(5, 5), textcoords="offset points", fontsize=11, fontweight="bold", color=MODEL, zorder=5, bbox=dict(fc="white", ec="none", alpha=.85, pad=1))
ax.set_xlim(lo0, lo1)
ax.set_ylim(la0, la1)
ax.set_aspect(1 / np.cos(np.radians(lat.mean())))
ax.set_xticks([])
ax.set_yticks([])
for s in ax.spines.values():
    s.set_color("#d5d9de")
ax.legend(handles=[Line2D([], [], c=GPS, marker=".", ls="none", ms=8, label="Real GPS"), Line2D([], [], c=MODEL, lw=2.6, label="Model with GPS off"), Line2D([], [], c=ROAD, lw=2.6, label="OpenStreetMap roads")], loc="lower right", frameon=True, framealpha=.92, fontsize=11)
sp = fig.add_subplot(g[1, 1])
for r in rows:
    sp.axvspan(r["start"], r["start"] + r["seconds"], color=MODEL, alpha=.09, lw=0)
valid = G.speed.values >= 0
sp.plot(t[valid], G.speed.values[valid] * 3.6, ".", c=GPS, ms=2.8, label="GPS speed")
off = np.zeros(len(R), bool)
for r in rows:
    off |= (R.second > r["start"]).values & (R.second <= r["start"] + r["seconds"]).values
sp.plot(R.second, np.where(off, R.speed * 3.6, np.nan), c=MODEL, lw=1.8, label="Expected speed")
sp.set_title("Speed (km/h). Shaded: GPS off", loc="left", fontsize=12, color=INK)
sp.set_xlabel("Seconds", color=MUTED)
sp.tick_params(colors=MUTED, labelsize=10)
sp.grid(axis="y", color="#e6e8eb", lw=.8)
sp.set_axisbelow(True)
for s in ("top", "right"):
    sp.spines[s].set_visible(False)
sp.legend(frameon=False, fontsize=10, loc="upper right", ncol=2)
tb = fig.add_subplot(g[0, 1])
tb.axis("off")
tb.set_title("Each time GPS was off", loc="left", fontsize=12, color=INK)
cells = [[str(k + 1), f"{r['seconds']:.0f} s", f"{r['distance']:.0f} m", f"{r['error']:.0f} m", f"{100 * r['error'] / max(r['distance'], 1):.0f}%"] for k, r in enumerate(rows)]
if cells:
    tab = tb.table(cellText=cells, colLabels=["", "Off for", "Driven", "Off by", "Drift"], loc="upper center", cellLoc="right", colWidths=[.1, .22, .22, .22, .2])
    tab.auto_set_font_size(False)
    tab.set_fontsize(12)
    tab.scale(1, 1.55)
    for (row, col), cell in tab.get_celld().items():
        cell.set_edgecolor("#e6e8eb")
        cell.visible_edges = "B"
        if row == 0:
            cell.set_text_props(color=MUTED)
drift = 100 * sum(r["error"] for r in rows) / max(sum(r["distance"] for r in rows), 1)
fig.text(.045, .945, "Ride " + os.path.basename(folder)[6:16] + "  " + os.path.basename(folder)[18:23].replace("-", ":"), fontsize=19, fontweight="bold", color=INK)
fig.text(.045, .905, f"{meta.get('seconds', 0) // 60:.0f} min, {meta.get('gps_distance_m', 0) / 1000:.1f} km by GPS, {len(rows)} GPS losses, total drift {drift:.1f}%. Replayed through the fixed phone code. Truth is the same phone's GPS.", fontsize=12.5, color=MUTED)
fig.savefig(out)
print(out, len(rows), round(drift, 1))
