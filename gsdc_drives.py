"""Turns the Google Smartphone Decimeter Challenge 2023 training traces (California; Pixel, Xiaomi and Samsung phones in a car)
into the system's 10 Hz input. Data: Kaggle smartphone-decimeter-2023, via the pre-processed copy of T. Suzuki (ION GNSS+ 2024).
Truth is the NovAtel SPAN RTK/INS ground_truth.csv at 1 Hz, which is independent of the phone.
Phone GNSS before an outage: the phone's own weighted-least-squares fix (WlsPosition in device_gnss.csv), held between epochs.
The logs carry no Android Location speed or course, so those come from truth with phone-like noise (0.2 m/s, 3 deg), and accuracy is fixed at 5 m.
IMU: UncalAccel, UncalGyro minus Android's own bias estimate, UncalMag minus bias.
usage: python3 -I gsdc_drives.py /Volumes/T7/idr_data/gsdc2023/dataset_2023 /Volumes/T7/idr_data/gsdc_drives"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sixphone_drives import block_mean, heading_from_track  # noqa: E402

HZ = 10


def ecef_to_lla(x, y, z):
    a, e2 = 6378137.0, 6.69437999014e-3
    b = a * np.sqrt(1 - e2)
    ep2 = (a * a - b * b) / (b * b)
    p = np.hypot(x, y)
    th = np.arctan2(z * a, p * b)
    lat = np.arctan2(z + ep2 * b * np.sin(th) ** 3, p - e2 * a * np.cos(th) ** 3)
    return np.degrees(lat), np.degrees(np.arctan2(y, x))


def imu(df, kind, bias=True):
    s = df[df.MessageType == kind].drop_duplicates("utcTimeMillis").sort_values("utcTimeMillis")
    v = s[["MeasurementX", "MeasurementY", "MeasurementZ"]].values.astype(float)
    if bias:
        v = v - s[["BiasX", "BiasY", "BiasZ"]].fillna(0).values.astype(float)
    return s.utcTimeMillis.values.astype(float) * 1e6, v


def build(folder, kind, out, rng):
    course, phone = folder.rstrip("/").split("/")[-2:]
    I = pd.read_csv(f"{folder}/device_imu.csv")
    ta, a = imu(I, "UncalAccel")
    tg, g = imu(I, "UncalGyro")
    tm, m = imu(I, "UncalMag")
    gt = pd.read_csv(f"{folder}/ground_truth.csv").drop_duplicates("UnixTimeMillis").sort_values("UnixTimeMillis")
    tt = gt.UnixTimeMillis.values.astype(float) * 1e6
    gn = pd.read_csv(f"{folder}/device_gnss.csv", usecols=["utcTimeMillis", "WlsPositionXEcefMeters", "WlsPositionYEcefMeters", "WlsPositionZEcefMeters"]).dropna().drop_duplicates("utcTimeMillis").sort_values("utcTimeMillis")
    tw = gn.utcTimeMillis.values.astype(float) * 1e6
    wlat, wlon = ecef_to_lla(gn.WlsPositionXEcefMeters.values, gn.WlsPositionYEcefMeters.values, gn.WlsPositionZEcefMeters.values)
    if len(ta) < 1000 or len(tg) < 1000 or len(tt) < 60:
        return None
    grid = np.arange(max(ta[0], tg[0], tt[0], tw[0]), min(ta[-1], tg[-1], tt[-1], tw[-1]), 1e9 / HZ)
    mm = block_mean(tm, m, grid) if len(tm) > 100 else np.full((len(grid), 3), np.nan)
    d = pd.DataFrame(np.c_[block_mean(ta, a, grid), block_mean(tg, g, grid), mm], columns=["ax", "ay", "az", "gx", "gy", "gz", "mx", "my", "mz"])
    d["session"] = 0
    true_speed = np.interp(grid, tt, np.maximum(gt.SpeedMps.values, 0.0))
    d["true_lat"], d["true_lon"] = np.interp(grid, tt, gt.LatitudeDegrees.values), np.interp(grid, tt, gt.LongitudeDegrees.values)
    d["true_speed"] = true_speed
    d["truth_ok"] = np.abs(tt[np.minimum(np.searchsorted(tt, grid), len(tt) - 1)] - grid) < 1.5e9
    d["true_heading"] = heading_from_track(d.true_lat.values, d.true_lon.values, d.true_speed.values)
    d["true_yaw_rate"] = np.gradient(np.unwrap(np.radians(d.true_heading.values))) * HZ
    held = np.maximum(np.searchsorted(tw, grid, side="right") - 1, 0)
    d["gps_lat"], d["gps_lon"] = wlat[held], wlon[held]
    epoch = np.searchsorted(tt, tw[held]).clip(0, len(tt) - 1)          # speed and course as at the held fix
    noise_v, noise_c = rng.normal(0, 0.2, len(tw)), rng.normal(0, 3.0, len(tw))
    d["gps_speed"] = np.maximum(gt.SpeedMps.values[epoch] + noise_v[held], 0.0)
    d["gps_course"] = (gt.BearingDegrees.values[epoch] + noise_c[held]) % 360
    d["gps_accuracy"] = 5.0
    d["real_obd"] = np.nan
    for c in d.columns:
        if d[c].dtype == np.float64 and c not in ("gps_lat", "gps_lon", "true_lat", "true_lon"):
            d[c] = d[c].astype(np.float32)
    key = f"GSDC__{kind}__{course}__{phone}"
    d.to_pickle(f"{out}/{key}.pkl")
    hz = lambda t: 1e9 / np.median(np.diff(t))
    wls_err = np.median(np.hypot((d.gps_lat - d.true_lat) * 111320, (d.gps_lon - d.true_lon) * 111320 * np.cos(np.radians(d.true_lat))))
    return f"{key:70s} {len(d) / HZ / 60:5.1f} min {d.true_speed.mean() * 3.6:4.0f} km/h stopped {100 * (d.true_speed < 0.5).mean():3.0f}%  accel {hz(ta):4.0f} Hz gyro {hz(tg):4.0f} Hz  WLS err {wls_err:4.1f} m"


def main():
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    settings = pd.read_csv(f"{root}/settings_train.csv")
    kinds = {(r.Course, r.Phone): r.Type for r in settings.itertuples()}
    rng = np.random.default_rng(2023)
    for folder in sorted(glob.glob(f"{root}/train/*/*")):
        course, phone = folder.split("/")[-2:]
        try:
            line = build(folder, kinds.get((course, phone), "Unknown"), out, rng)
        except Exception as e:                       # one bad trace must not stop the rest
            line = f"{course}/{phone} skipped: {type(e).__name__}: {e}"
        if line:
            print(line, flush=True)


if __name__ == "__main__":
    main()
