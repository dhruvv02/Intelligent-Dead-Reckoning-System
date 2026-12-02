"""Turns comma2k19 chunks into the v10 system's 10 Hz input, reading the sensor files straight from the zip (no video).
Motion sensors are averaged to 10 Hz (accelerometer 100 Hz, gyro 10 Hz), GPS is held between fixes, truth is comma's fused global pose.
real_obd holds the car's wheel speed from CAN. There is no magnetometer in these logs, so the compass columns stay at zero.
A missing minute starts a new session, so outages never cross it. The files give no GPS accuracy, so ASSUMED_ACCURACY_M stands in.

usage: python3 -I comma_drives.py /Volumes/T7/idr_data/comma2k19/Chunk_1.zip /Volumes/T7/idr_data/comma_drives [qcom|ublox]
"""
import io
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sixphone_drives import block_mean, heading_from_track  # noqa: E402

HZ = 10
ASSUMED_ACCURACY_M = 5.0
MAX_GAP_S = 1.0


def ecef_to_lat_lon(p):
    """WGS84 earth-centred metres to latitude and longitude in degrees (Bowring's formula)."""
    a, e2 = 6378137.0, 6.69437999014e-3
    b = a * np.sqrt(1 - e2)
    ep2 = (a * a - b * b) / (b * b)
    r = np.hypot(p[:, 0], p[:, 1])
    th = np.arctan2(p[:, 2] * a, r * b)
    lat = np.arctan2(p[:, 2] + ep2 * b * np.sin(th) ** 3, r - e2 * a * np.cos(th) ** 3)
    return np.degrees(lat), np.degrees(np.arctan2(p[:, 1], p[:, 0]))


def read_series(z, folders, name):
    """One sensor over a run of segments, in time order, with repeated times removed."""
    t, v = [], []
    for f in folders:
        try:
            t.append(np.load(io.BytesIO(z.read(f"{f}/processed_log/{name}/t")), allow_pickle=False))
            v.append(np.load(io.BytesIO(z.read(f"{f}/processed_log/{name}/value")), allow_pickle=False))
        except KeyError:
            continue
    if not t:
        return np.empty(0), np.empty((0, 3))
    t, v = np.concatenate(t), np.concatenate(v)
    t, keep = np.unique(t, return_index=True)
    return t, v[keep]


def read_pose(z, folders):
    t, p, u = [], [], []
    for f in folders:
        t.append(np.load(io.BytesIO(z.read(f"{f}/global_pose/frame_times")), allow_pickle=False))
        p.append(np.load(io.BytesIO(z.read(f"{f}/global_pose/frame_positions")), allow_pickle=False))
        u.append(np.load(io.BytesIO(z.read(f"{f}/global_pose/frame_velocities")), allow_pickle=False))
    t, p, u = np.concatenate(t), np.vstack(p), np.vstack(u)
    t, keep = np.unique(t, return_index=True)
    return t, p[keep], u[keep]


def build_session(z, folders, session, gps_name):
    ta, a = read_series(z, folders, "IMU/accelerometer")
    ty, y = read_series(z, folders, "IMU/gyro")
    tc, c = read_series(z, folders, "CAN/speed")
    tf, pos, vel = read_pose(z, folders)
    tq, q = read_series(z, folders, f"GNSS/live_gnss_{gps_name}")
    tu, u = read_series(z, folders, "GNSS/live_gnss_ublox")
    grid = np.arange(max(ta[0], ty[0], tf[0]), min(ta[-1], ty[-1], tf[-1]), 1.0 / HZ)
    d = pd.DataFrame(np.c_[block_mean(ta, a, grid), block_mean(ty, y, grid)], columns=["ax", "ay", "az", "gx", "gy", "gz"])
    d["mx"], d["my"], d["mz"] = 0.0, 0.0, 0.0
    d["session"] = session
    held = np.searchsorted(tq, grid, side="right") - 1          # value columns: lat, lon, speed, UTC ms, altitude, bearing
    have = held >= 0
    first = np.maximum(held, 0)
    d["gps_lat"], d["gps_lon"] = np.where(have, q[first, 0], 0.0), np.where(have, q[first, 1], 0.0)
    d["gps_speed"], d["gps_course"] = np.where(have, q[first, 2], 0.0), np.where(have, q[first, 5], 0.0)
    d["gps_accuracy"] = np.where(have, ASSUMED_ACCURACY_M, 999.0)
    lat, lon = ecef_to_lat_lon(pos)
    d["true_lat"], d["true_lon"] = np.interp(grid, tf, lat), np.interp(grid, tf, lon)
    d["true_speed"] = np.interp(grid, tf, np.linalg.norm(vel, axis=1))
    near = np.minimum(np.searchsorted(tf, grid), len(tf) - 1)
    d["truth_ok"] = np.abs(tf[near] - grid) < 1.0
    d["true_heading"] = heading_from_track(d.true_lat.values, d.true_lon.values, d.true_speed.values)
    d["true_yaw_rate"] = np.gradient(np.unwrap(np.radians(d.true_heading.values))) * HZ
    d["real_obd"] = np.interp(grid, tc, c.ravel())
    ublox_error = np.nan
    if len(tu):
        i = np.minimum(np.searchsorted(tf, tu), len(tf) - 1)
        ublox_error = float(np.median(111320 * np.hypot(u[:, 0] - lat[i], (u[:, 1] - lon[i]) * np.cos(np.radians(lat[i])))))
    return d, len(tq), ublox_error


def minute_runs(minutes):
    """Splits sorted segment numbers wherever a minute is missing."""
    runs, run = [], [minutes[0]]
    for m in minutes[1:]:
        if m == run[-1] + 1:
            run.append(m)
        else:
            runs.append(run)
            run = [m]
    runs.append(run)
    return runs


def build_drive(z, root, drive, minutes, out, gps_name):
    car, date = drive.split("|")
    key = f"comma_{car[:8]}__highway__{date}__EON"
    runs = minute_runs(minutes)
    parts, fixes, ublox = [], 0, []
    for session, r in enumerate(runs):
        d, n, e = build_session(z, [f"{root}/{drive}/{m}" for m in r], session, gps_name)
        parts.append(d)
        fixes += n
        ublox.append(e)
    d = pd.concat(parts, ignore_index=True)
    for c in d.columns:
        if d[c].dtype == np.float64 and c not in ("gps_lat", "gps_lon", "true_lat", "true_lon"):
            d[c] = d[c].astype(np.float32)
    d.to_pickle(f"{out}/{key}.pkl")
    gps_error = np.nanmedian(111320 * np.hypot(d.gps_lat - d.true_lat, (d.gps_lon - d.true_lon) * np.cos(np.radians(d.true_lat))))
    can = d.real_obd.values[d.true_speed.values > 3] / d.true_speed.values[d.true_speed.values > 3]
    return f"{key} {len(d) / 600:5.1f} min, {len(runs)} session(s), speed {d.true_speed.mean() * 3.6:3.0f} km/h, {gps_name} {fixes / (len(d) / HZ):.2f} fixes/s error {gps_error:5.1f} m, ublox error {np.nanmedian(ublox):5.1f} m, wheel/truth speed {np.median(can):.3f}"


def main():
    path, out = sys.argv[1], sys.argv[2]
    gps_name = sys.argv[3] if len(sys.argv) > 3 else "qcom"
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        parts = [n.split("/") for n in z.namelist() if n.endswith("global_pose/frame_times")]
        root = parts[0][0]
        drives = {}
        for p in parts:
            drives.setdefault(p[1], []).append(int(p[2]))
        for drive, minutes in sorted(drives.items()):
            print(build_drive(z, root, drive, sorted(minutes), out, gps_name), flush=True)


if __name__ == "__main__":
    main()
