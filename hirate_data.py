"""Builds per-second features from the six-phone dataset on the external drive.
For each phone and recording it keeps: the current system's 89 features (from sensors averaged to 10 Hz, as the
v10 system would see them), vibration above 5 Hz up to the phone's limit, and the true speed. Past data only.

usage: python3 -I hirate_data.py /Volumes/T7/idr_data out/hirate
"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                  # the v10 system, for its features only

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import idr_all_in_one_new as legacy  # noqa: E402

PHONES = ("iPhone_8_Plus", "iPhone_15_Pro_Max", "Galaxy_S10", "Galaxy_Z_Fold5", "Mi_11", "Mi_15")
BANDS = ((5, 10), (10, 20), (20, 35), (35, 50), (50, 80), (80, 120), (120, 160), (160, 199))
WINDOW_S = 2.0                             # each spectrum looks at the last 2 s


def read_xyz(path):
    d = pd.read_csv(path, usecols=["time", "x", "y", "z"]).dropna().drop_duplicates("time").sort_values("time")
    return d["time"].values.astype(np.int64), d[["x", "y", "z"]].values.astype(np.float64)


def read_motion(folder, phone):
    if phone.startswith("iPhone"):                         # iPhones log motion without gravity, and gravity apart
        ta, a = read_xyz(f"{folder}/Accelerometer.csv")
        tg, g = read_xyz(f"{folder}/Gravity.csv")
        a = a + np.c_[[np.interp(ta.astype(float), tg.astype(float), g[:, i]) for i in range(3)]].T
    else:
        ta, a = read_xyz(f"{folder}/TotalAcceleration.csv")
    ty, y = read_xyz(f"{folder}/Gyroscope.csv")
    return ta, a, ty, y


def band_features(signal, fs, seconds):
    """Log power per band and the strongest vibration frequency, from the last WINDOW_S before each second."""
    n = int(WINDOW_S * fs)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    hann = np.hanning(n)
    power_bands = np.full((len(seconds), len(BANDS)), np.nan, dtype=np.float32)
    peak, centre = np.full(len(seconds), np.nan, dtype=np.float32), np.full(len(seconds), np.nan, dtype=np.float32)
    usable = [b for b in BANDS if b[1] <= fs / 2]
    low = (freqs >= 5) & (freqs < min(50, fs / 2))
    for start in range(0, len(seconds), 300):
        rows = np.arange(start, min(start + 300, len(seconds)))
        ends = (seconds[rows] * fs).astype(int)
        ok = ends >= n
        if not ok.any():
            continue
        win = signal[ends[ok, None] - n + np.arange(n)[None, :]]
        spec = np.abs(np.fft.rfft((win - win.mean(1, keepdims=True)) * hann, axis=1)) ** 2
        for j, (lo, hi) in enumerate(BANDS):
            if (lo, hi) in usable:
                power_bands[rows[ok], j] = np.log(spec[:, (freqs >= lo) & (freqs < hi)].mean(1) + 1e-10)
        part = spec[:, low]
        peak[rows[ok]] = freqs[low][part.argmax(1)]
        centre[rows[ok]] = (part * freqs[low]).sum(1) / (part.sum(1) + 1e-10)
    return np.c_[power_bands, peak, centre]


def build(args):
    recording, phone, out = args
    parts = recording.rstrip("/").split("/")[-3:]
    target = f"{out}/{parts[0]}__{parts[1]}__{parts[2]}__{phone}.npz"
    if os.path.exists(target):
        return target
    folder = f"{recording}/{phone}"
    try:
        ta, a, ty, y = read_motion(folder, phone)
    except (FileNotFoundError, ValueError) as e:
        return f"SKIP {target}: {e}"
    rate = (len(ta) - 1) / ((ta[-1] - ta[0]) / 1e9)
    fs = 400 if rate > 300 else 100
    t0, t1 = max(ta[0], ty[0]), min(ta[-1], ty[-1])
    grid = np.arange(t0, t1, 1e9 / fs)
    A = np.c_[[np.interp(grid, ta.astype(float), a[:, i]) for i in range(3)]].T
    Y = np.c_[[np.interp(grid, ty.astype(float), y[:, i]) for i in range(3)]].T
    del a, y
    step = fs // 10                                        # what a 10 Hz system would see: averaged, as in v10
    keep = len(grid) // step * step
    tens = pd.DataFrame(np.c_[A[:keep].reshape(-1, step, 3).mean(1), Y[:keep].reshape(-1, step, 3).mean(1)], columns=["ax", "ay", "az", "gx", "gy", "gz"])
    F = legacy.ai_features(tens)
    gravity = pd.DataFrame(A).rolling(10 * fs, min_periods=fs).mean().bfill().values
    down = gravity / np.maximum(np.linalg.norm(gravity, axis=1, keepdims=True), 1e-6)
    linear = A - gravity
    vertical = (linear * down).sum(1)
    horizontal = np.linalg.norm(linear - vertical[:, None] * down, axis=1)
    rotation = np.linalg.norm(Y, axis=1)
    del A, Y, gravity, down, linear
    seconds = np.arange(len(F), dtype=float)
    B = np.hstack([band_features(s, fs, seconds) for s in (vertical, horizontal, rotation)])
    truth = pd.read_csv(glob.glob(f"{recording}/Ground_Truth/*.csv")[0], usecols=["time_unix_ns", "speed_kmh", "obd_speed_kmh", "latitude_deg", "longitude_deg"], low_memory=False)
    valid = truth.speed_kmh.notna().values
    when = t0 + seconds * 1e9
    tt = truth.time_unix_ns.values[valid].astype(float)
    v = np.interp(when, tt, truth.speed_kmh.values[valid] / 3.6)
    nearest = np.minimum(np.searchsorted(tt, when), len(tt) - 1)
    v[np.abs(tt[nearest] - when) > 3e9] = np.nan           # no truth close to this second
    o = truth.obd_speed_kmh.notna().values
    obd = np.interp(when, truth.time_unix_ns.values[o].astype(float), truth.obd_speed_kmh.values[o] / 3.6) if o.any() else np.full(len(when), np.nan)
    lat = np.interp(when, tt, truth.latitude_deg.values[valid])
    lon = np.interp(when, tt, truth.longitude_deg.values[valid])
    np.savez_compressed(target, F=F.values.astype(np.float32), B=B.astype(np.float32), v=v.astype(np.float32), obd=obd.astype(np.float32), lat=lat, lon=lon, rate=rate, fs=fs, columns=np.array(list(F.columns)))
    return f"{target} rate {rate:.0f} Hz, {len(F)} s, speed mean {np.nanmean(v):.1f} m/s, truth missing {100 * np.isnan(v).mean():.0f}%"


def main():
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    recordings = sorted(os.path.dirname(os.path.dirname(p)) for p in glob.glob(f"{root}/VW_*/*/recording_*/Ground_Truth/*.csv") if not os.path.basename(p).startswith("._"))
    jobs = [(r, p, out) for r in recordings for p in PHONES]
    print(len(recordings), "recordings", len(jobs), "phone recordings", flush=True)
    with ProcessPoolExecutor(5) as pool:
        for line in pool.map(build, jobs):
            print(line.replace(out + "/", ""), flush=True)


if __name__ == "__main__":
    main()
