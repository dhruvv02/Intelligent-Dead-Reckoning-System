"""Experiment 3, sample only. How good is the wheel-rotation speedometer on data after calibration?
Calibrate on the first CAL_S seconds using the truth speed at that time (GPS speed would be close), then read speed per second.
'peak' takes the best comb score alone. 'near' only looks within +-3 m/s of the truth, which shows how well a tracker that already knows
roughly where it is could do. Reported beside the error of simply holding the speed from 30 s earlier."""
import common
import numpy as np
import pandas as pd
import tyre

CAL_S = 300


def test(name, vert, v):
    n = min(len(v), len(vert) // tyre.FS)
    if n < CAL_S + 120:
        return []
    rows_out = []
    for window in (2, 4):
        S, f = tyre.flat_spectrogram(vert, n, window)
        speed = v[window // 2:n - (window - window // 2)][:len(S)]        # speed at the middle of each window
        ratio, z, _ = tyre.calibrate(S, f, speed, np.arange(0, CAL_S))
        if ratio is None:
            continue
        for t in range(CAL_S, len(S)):
            s = speed[t]
            if not np.isfinite(s) or s < 1:
                continue
            c = tyre.comb(S[t], f, ratio)
            near = np.abs(tyre.SPEEDS - s) <= 3.0
            rows_out.append(dict(name=name, window=window, ratio=ratio, z=z, v=s, peak=tyre.SPEEDS[np.argmax(c)], near=tyre.SPEEDS[near][np.argmax(c[near])], hold=speed[t - 30], contrast=c.max() - np.median(c)))
    return rows_out


SETS = [("Golf urban S10", common.sixphone_raw("VW_Golf", "Urban_Road", "recording_1", "Galaxy_S10")), ("Golf highway iPhone8", common.sixphone_raw("VW_Golf", "Highway", "recording_1", "iPhone_8_Plus")), ("Passat urban iPhone15", common.sixphone_raw("VW_Passat", "Urban_Road", "recording_1", "iPhone_15_Pro_Max")), ("Passat exprway Mi11", common.sixphone_raw("VW_Passat", "Expressway", "recording_1", "Mi_11")), ("comma car1", common.comma_raw(1, "2018-08-17--12-07-08")), ("comma car2", common.comma_raw(3, "2018-05-13--12-07-39")), ("STRIDE aggressive", common.stride_raw("Road Data/Driving Behaviour/2. Aggressive"))]
R = []
for name, (vert, v) in SETS:
    R += test(name, vert, v)
    print("done", name, flush=True)
r = pd.DataFrame(R)
r.to_csv(f"{common.HERE}/out/exp3.csv", index=False)
r["band"] = pd.cut(r.v, [0, 5, 10, 15, 20, 25, 45])
f = lambda q: pd.Series(dict(n=len(q), ratio=q.ratio.iloc[0], z=q.z.iloc[0], kmh=q.v.mean() * 3.6, peak_mae=(q.peak - q.v).abs().mean(), peak_w1=100 * ((q.peak - q.v).abs() < 1).mean(), near_mae=(q.near - q.v).abs().mean(), near_w1=100 * ((q.near - q.v).abs() < 1).mean(), hold_mae=(q.hold - q.v).abs().mean()))
pd.set_option("display.width", 170)
print(r.groupby(["window", "name"], sort=False).apply(f, include_groups=False).round(2).to_string())
print("\n4 s window, by speed band (m/s):")
print(r[r.window == 4].groupby("band", observed=True).apply(lambda q: pd.Series(dict(n=len(q), peak_mae=(q.peak - q.v).abs().mean(), peak_w1=100 * ((q.peak - q.v).abs() < 1).mean(), near_mae=(q.near - q.v).abs().mean(), near_w1=100 * ((q.near - q.v).abs() < 1).mean(), hold_mae=(q.hold - q.v).abs().mean())), include_groups=False).round(2).to_string())
