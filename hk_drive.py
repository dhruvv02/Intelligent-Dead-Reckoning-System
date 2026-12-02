"""Hong Kong tunnel (UrbanNav-HK-Tunnel-1, MIT licence) in the system's 10 Hz format.
Phone IMU: Xiaomi 8 at about 240 Hz, averaged to 10 Hz; no magnetometer in the file. Truth: SPAN-CPT at 1 Hz.
There is no phone GPS log in a simple form, so GPS before the tunnel is the truth plus 3 m noise at 1 Hz.
usage: python3 -I hk_drive.py                                  the tunnel
       python3 -I hk_drive.py deep                             Deep-Urban-1 (Whampoa), for navigation tests in city traffic"""
import os, sys
import numpy as np, pandas as pd
U = "/Volumes/T7/idr_data/urbannav"
DEEP = len(sys.argv) > 1 and sys.argv[1] == "deep"
imu = pd.read_csv(f"{U}/phone_imu_deep_urban1.csv" if DEEP else f"{U}/phone_imu_tunnel_1.csv")
t = imu["%time"].values.astype(float) / 1e9
rows = [l.split() for l in open(f"{U}/UrbanNav_whampoa_raw.txt" if DEEP else f"{U}/UrbanNav_tunnel_GT_raw.txt").read().splitlines()[2:] if l.strip()]
u = np.array([float(r[0]) for r in rows])
lat = np.array([float(r[3]) + float(r[4]) / 60 + float(r[5]) / 3600 for r in rows])
lon = np.array([float(r[6]) + float(r[7]) / 60 + float(r[8]) / 3600 for r in rows])
vx, vy = np.array([float(r[10]) for r in rows]), np.array([float(r[11]) for r in rows])
head = np.array([float(r[18]) for r in rows])          # columns: time 0-2, lat 3-5, lon 6-8, height 9, velocity 10-12, acc 13-15, roll, pitch, heading
grid = np.arange(max(t[0], u[0]), min(t[-1], u[-1]), 0.1)
idx = np.clip(np.searchsorted(grid, t), 0, len(grid) - 1)
def block(col):
    return np.bincount(idx, weights=imu[col].values, minlength=len(grid)) / np.maximum(np.bincount(idx, minlength=len(grid)), 1)
d = pd.DataFrame({"ax": block("field.linear_acceleration.x"), "ay": block("field.linear_acceleration.y"), "az": block("field.linear_acceleration.z"),
                  "gx": block("field.angular_velocity.x"), "gy": block("field.angular_velocity.y"), "gz": block("field.angular_velocity.z")})
d["mx"], d["my"], d["mz"] = np.nan, np.nan, np.nan
d["session"] = 0
d["true_lat"], d["true_lon"] = np.interp(grid, u, lat), np.interp(grid, u, lon)
d["true_speed"] = np.interp(grid, u, np.hypot(vx, vy))
d["true_heading"] = np.degrees(np.unwrap(np.radians(np.interp(grid, u, np.degrees(np.unwrap(np.radians(head))))))) % 360
d["true_yaw_rate"] = 0.0
d["truth_ok"] = True
rng = np.random.default_rng(0)
second = np.floor(grid - grid[0]).astype(int)
noise_n, noise_e = rng.normal(0, 3 / 111320, second.max() + 1), rng.normal(0, 3 / (111320 * np.cos(np.radians(22.3))), second.max() + 1)
first = np.r_[True, second[1:] != second[:-1]]
fix = np.where(first)[0]
d["gps_lat"] = (d.true_lat.values + noise_n[second])[np.repeat(fix, np.diff(np.r_[fix, len(d)]))]
d["gps_lon"] = (d.true_lon.values + noise_e[second])[np.repeat(fix, np.diff(np.r_[fix, len(d)]))]
d["gps_speed"] = d.true_speed.values[np.repeat(fix, np.diff(np.r_[fix, len(d)]))]
d["gps_course"] = d.true_heading.values[np.repeat(fix, np.diff(np.r_[fix, len(d)]))]
d["gps_accuracy"] = 5.0
if DEEP:
    d["real_obd"] = np.nan                                     # no vehicle speed in this recording
    os.makedirs(f"{U}/deep_drive", exist_ok=True)
    d.to_pickle(f"{U}/deep_drive/HK__DeepUrban__1__Xiaomi8.pkl")
else:
    d.to_pickle(f"{U}/hk_tunnel.pkl")
print(len(d) / 10, "s; distance km", round(d.true_speed.sum() / 1e4, 2), "accel norm", round(float(np.linalg.norm(d[["ax", "ay", "az"]].values, axis=1).mean()), 2), "heading sample", d.true_heading.values[::900].round(0).tolist())
