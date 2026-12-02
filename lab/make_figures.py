"""Figures for the research write-up. Built from saved results and the raw data, nothing typed by hand."""
import glob
import common
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tyre

OUT = f"{common.HERE}/figures"
UP = common.os.path.dirname(common.HERE)
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
COL = {"Golf": "#2a78d6", "Passat": "#eb6834", "comma car 1": "#1baf7a", "comma car 2": "#eda100"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})
RATIOS = np.arange(0.2, 2.3, 0.005)


def spectrogram(vert, n):
    S, f = tyre.flat_spectrogram(vert, n, 4)
    return S, f


def profile(pieces):
    total, count = np.zeros(len(RATIOS)), np.zeros(len(RATIOS))
    for vert, v in pieces:
        n = min(len(v), len(vert) // 100)
        S, f = spectrogram(vert, n)
        speed = v[2:n - 2][:len(S)]
        df = f[1] - f[0]
        for t in np.where(np.isfinite(speed) & (speed > 6))[0]:
            i = np.round((RATIOS * speed[t] - f[0]) / df).astype(int)
            ok = (i >= 0) & (i < len(f))
            total[ok] += S[t, i[ok]]
            count[ok] += 1
    return total / np.maximum(count, 1)


# Figure 1: the wheel signal. Left, spectrum against speed for one car. Right, the same harmonics at a different ratio for each car.
six = lambda car, env, rec, phone: common.sixphone_raw(car, env, rec, phone)
golf = [six("VW_Golf", e, r, p) for e, r in (("Highway", "recording_1"), ("Expressway", "recording_1"), ("Urban_Road", "recording_1")) for p in ("Mi_11", "iPhone_8_Plus")]
passat = [six("VW_Passat", e, r, p) for e, r in (("Highway", "recording_1"), ("Expressway", "recording_1"), ("Urban_Road", "recording_1")) for p in ("Mi_11", "iPhone_8_Plus")]
comma1 = [common.comma_raw(1, d) for d in ("2018-08-14--10-32-01", "2018-08-17--14-17-47", "2018-08-02--08-34-47", "2018-08-17--12-07-08")]
comma2 = [common.comma_raw(3, d) for d in ("2018-05-13--12-07-39", "2018-05-18--10-58-35", "2018-05-03--09-25-46", "2018-05-01--10-47-27")]
bands = np.arange(4, 37, 1.0)
M, N = None, np.zeros(len(bands) - 1)
for vert, v in golf:
    n = min(len(v), len(vert) // 100)
    S, f = spectrogram(vert, n)
    speed = v[2:n - 2][:len(S)]
    keep = np.searchsorted(f, 40.0)
    if M is None:
        M = np.zeros((len(bands) - 1, keep))
    for t in np.where(np.isfinite(speed))[0]:
        b = np.searchsorted(bands, speed[t]) - 1
        if 0 <= b < len(N):
            M[b] += S[t, :keep]
            N[b] += 1
ok = N >= 20
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1, 1.25]))
image = M[ok] / N[ok, None]
a.imshow(np.clip(image, 0, np.percentile(image, 99.5)), aspect="auto", origin="lower", extent=[f[0], f[keep - 1], bands[:-1][ok][0], bands[1:][ok][-1]], cmap="Blues")
ys = np.array([bands[:-1][ok][0], bands[1:][ok][-1]])
for k in (1, 2, 3, 4):
    a.plot(k * 0.515 * ys, ys, color=INK, lw=0.7, ls=(0, (4, 3)))
    x = k * 0.515 * 33
    if x < 39:
        a.text(x + 0.3, 33.3, f"{k}×", fontsize=8, color=INK)
a.set_xlim(f[0], 40)
a.set_ylim(ys)
a.set_xlabel("Vibration frequency (Hz)")
a.set_ylabel("True speed (m/s)")
a.set_title("VW Golf: vibration rises in step with speed", loc="left", fontsize=10)
curves = {"Golf": golf, "Passat": passat, "comma car 1": comma1, "comma car 2": comma2}
for i, (name, pieces) in enumerate(curves.items()):
    p = profile(pieces)
    j = np.argmax(np.where((RATIOS > 0.42) & (RATIOS < 0.62), p, -9))
    offset = (3 - i) * 1.5
    b.plot(RATIOS, p + offset, color=COL[name], lw=1.2)
    b.text(2.31, offset, f"{name}\n{1 / RATIOS[j]:.2f} m", fontsize=8, va="center", color=INK)
    b.plot(RATIOS[j], p[j] + offset, "o", ms=4, color=COL[name], mec=SURFACE, mew=1)
b.set_xlim(0.2, 2.3)
b.set_yticks([])
b.spines["left"].set_visible(False)
b.set_xlabel("Frequency divided by speed (1/m)")
b.set_title("Each car has its own ratio. The first peak gives tyre circumference", loc="left", fontsize=10)
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_wheel_signal.png", dpi=170)

# Figure 2: before and after tonight, by dataset.
rd = lambda l: pd.read_csv(f"{UP}/out/sixphone_nav_{l}.csv")
many = lambda stem: pd.concat([rd(f"{stem}_c{k}") for k in range(6, 11)])
ROWS = [("Comma, new car, road and country", many("rest_nocomma"), many("restncx")), ("Comma, new car, same road", many("rest_car1"), many("restx")), ("Six-phone, new car, same country", rd("six_allcomma"), rd("six_x")), ("Hong Kong city traffic", rd("dmap_final"), rd("dmap_z")), ("Bangladesh, STRIDE", rd("st_final"), rd("st_z")), ("Bangladesh, RoadSens", rd("rs_final"), rd("rs_z"))]
pick = lambda r: r[(r.method == "6 FULL+map") & (r.tunnel_s == 60)]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for a, (metric, title) in zip(axes, (("median", "Median drift at 60 s (%). Lower is better"), ("total", "Total error at 60 s (%). Lower is better"))):
    for i, (name, x, y) in enumerate(ROWS[::-1]):
        f_ = (lambda q: q.drift_pct.median()) if metric == "median" else (lambda q: 100 * q.error_m.sum() / q.distance_m.sum())
        p, q = f_(pick(x)), f_(pick(y))
        a.plot([p, q], [i, i], color=MUTED, lw=1.2, zorder=1)
        a.scatter([p], [i], s=46, color="#c3c2b7", edgecolor=SURFACE, lw=1, zorder=2, label="Before tonight" if i == 0 else None)
        a.scatter([q], [i], s=46, color="#2a78d6", edgecolor=SURFACE, lw=1, zorder=3, label="Now, first drive of a car" if i == 0 else None)
        a.text(q - 0.6 if q < p else q + 0.6, i + 0.2, f"{q:.1f}", fontsize=8, ha="center", color=INK)
    a.axvline(10, color=GRID, lw=1, zorder=0)
    a.set_title(title, loc="left", fontsize=10)
    a.set_xlim(0, 30)
    a.grid(axis="x", color=GRID, lw=0.6)
    a.set_axisbelow(True)
axes[0].set_yticks(range(len(ROWS)))
axes[0].set_yticklabels([r[0] for r in ROWS[::-1]])
axes[0].set_ylim(-0.5, len(ROWS) - 0.4)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper center", ncol=2)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(f"{OUT}/fig2_before_after.png", dpi=170)

# Figure 3: error against speed, in metres. Percent falls with speed, metres do not.
r = pd.concat([pick(rd("six_x")).assign(set="Six-phone"), pick(many("restx")).assign(set="Comma"), pick(rd("dmap_z")).assign(set="Hong Kong"), pick(rd("st_z")).assign(set="STRIDE")])
r["kmh"] = r.distance_m / 60 * 3.6
edges = [0, 15, 30, 45, 60, 80, 100, 120, 160]
r["band"] = pd.cut(r.kmh, edges)
g = r.groupby("band", observed=True).agg(n=("kmh", "size"), kmh=("kmh", "median"), metres=("error_m", "median"), pct=("drift_pct", "median"), u10=("drift_pct", lambda d: 100 * (d < 10).mean())).reset_index()
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.4), sharex=True)
for ax, col, title in ((a, "metres", "Median error at 60 s (m)"), (b, "u10", "Outages under 10 % drift at 60 s (%)")):
    ax.plot(g.kmh, g[col], color="#2a78d6", lw=2, marker="o", ms=6, mec=SURFACE, mew=1.2)
    for x_, y_ in zip(g.kmh, g[col]):
        ax.annotate(f"{y_:.0f}", (x_, y_), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("Average speed in the outage (km/h)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_ylim(0, max(g[col]) * 1.2)
b.set_ylim(0, 110)
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_speed.png", dpi=170)
print(g.round(1).to_string())
