"""First real rides (4 Nov): how the phone engine did, from a replay through the phone's own code.
Scores each real GPS return, and each simulated cut where GPS was really there, for position, speed and heading. usage: python3 analyse.py DRIVES_FOLDER REPLAY_FOLDER [label]"""
import glob
import os
import sys

import numpy as np
import pandas as pd

pd.set_option("display.width", 190)
pd.set_option("display.max_rows", 200)
drives, replay = sys.argv[1], sys.argv[2]


def dist(a, b, c, d):
    return np.hypot((a - c) * 111320, (b - d) * 111320 * np.cos(np.radians(a)))


def wrap(a):
    return (a + 180) % 360 - 180


def real_returns():
    out = []
    for path in sorted(glob.glob(f"{replay}/*__plain.csv")):
        name = os.path.basename(path).split("__")[0]
        R = pd.read_csv(path)
        G = pd.read_csv(f"{drives}/{name}/Location.csv").sort_values("time").reset_index(drop=True)
        t0 = pd.read_csv(f"{drives}/{name}/TotalAcceleration.csv", usecols=["time"], nrows=1).time[0]
        tt = (G.time.values - t0) / 1e9
        for i in np.where(np.diff(tt) > 5)[0]:
            a, b = G.iloc[i], G.iloc[i + 1]
            ta, tb = tt[i], tt[i + 1]
            row = R[R.second <= tb].iloc[-1]
            dt = tb - ta
            hx = a.latitude + a.speed * dt * np.cos(np.radians(a.bearing)) / 111320
            hy = a.longitude + a.speed * dt * np.sin(np.radians(a.bearing)) / (111320 * np.cos(np.radians(a.latitude)))
            during = R[(R.second > ta) & (R.second <= tb)]
            out.append(dict(drive=name[-8:], start=round(ta), seconds=round(dt), distance=round(during.speed.fillna(0).sum()), error=round(float(dist(row.lat, row.lon, b.latitude, b.longitude)), 1), plain_phone=round(float(dist(hx, hy, b.latitude, b.longitude)), 1), heading_err=round(float(abs(wrap(row.heading - b.bearing)))) if b.speed > 2 else np.nan, status=row.status, first_accuracy=b.horizontalAccuracy, v_in=round(a.speed * 3.6), v_out=round(b.speed * 3.6), est_v=round(row.speed * 3.6)))
    return pd.DataFrame(out)


def cuts():
    rows = []
    for path in sorted(glob.glob(f"{replay}/*__*_*.csv")):
        base = os.path.basename(path)[:-4]
        name, spec = base.split("__")
        if spec == "plain":
            continue
        start, length = map(float, spec.split("_"))
        R = pd.read_csv(path)
        w = R[(R.second >= start) & (R.second < start + length) & (R.gps_age < 2.0)].copy()
        if len(w) < length * 0.9:
            continue
        w["err"] = dist(w.lat, w.lon, w.gps_lat, w.gps_lon)
        w["t"] = w.second - start
        w["cut"] = base[-20:]
        rows.append(w)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


if __name__ == "__main__":
    r = real_returns()
    print("Real GPS returns: model's position against the first fix back")
    print(r.to_string(index=False))
    print(f"  total error / estimated distance {100 * r.error.sum() / r.distance.sum():.1f}%, plain phone {100 * r.plain_phone.sum() / r.distance.sum():.1f}%, median error {r.error.median():.0f} m against {r.plain_phone.median():.0f} m, better in {(r.error < r.plain_phone).sum()} of {len(r)}, heading at return: median {r.heading_err.median():.0f} deg, worst {r.heading_err.max():.0f} deg")
    c = cuts()
    if len(c):
        ok = c[c.gps_speed >= 0]
        moving = ok[ok.gps_speed > 2]
        rate = moving.sort_values(["cut", "second"]).groupby("cut").gps_course.transform(lambda x: np.abs(wrap(x.diff())))
        print(f"\nCuts where GPS was really there: {c.cut.nunique()} cuts, {len(c)} s")
        print(c.groupby(pd.cut(c.t, [-1, 5, 10, 15, 20, 30, 45, 60])).err.agg(["count", "median", "max"]).round(1).to_string())
        print(f"Speed: model against GPS, mean absolute error {(ok.speed - ok.gps_speed).abs().mean() * 3.6:.1f} km/h, bias {(ok.speed - ok.gps_speed).mean() * 3.6:+.1f} km/h, GPS mean {ok.gps_speed.mean() * 3.6:.1f} km/h")
        herr = np.abs(wrap(moving.heading - moving.gps_course))
        print(f"Heading: median error {herr.median():.1f} deg overall")
        print(pd.DataFrame(dict(err=herr, rate=rate)).groupby(pd.cut(rate, [-1, 3, 8, 15, 90])).err.agg(["count", "median", lambda x: x.quantile(.9)]).round(1).rename(columns={"<lambda_0>": "p90"}).to_string())
