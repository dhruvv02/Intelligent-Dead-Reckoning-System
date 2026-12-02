"""How much computing do the new parts need? Single thread, on this Mac. Compared with the time available: one second per second of driving."""
import pickle, time, os
os.environ["OMP_NUM_THREADS"] = "1"
import common
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import tyre, practice
import idr_all_in_one_new as legacy

key = "VW_Golf__Highway__recording_1__Mi_11"
d = pd.read_pickle(f"{common.T7}/drives10hz/{key}.pkl")
with np.load(f"{common.T7}/raw100/{key}.npz") as z:
    vert = z["x"][:, 0]
n = len(d) // 10
t = time.perf_counter(); tr = tyre.TyreTracker(vert, d.gps_speed.values[::10]); a = time.perf_counter() - t
print(f"spectrogram: {1000 * a / n:.2f} ms per second of driving ({n} s)")
t = time.perf_counter(); tr.ratio(1800); b = time.perf_counter() - t
print(f"one calibration over 10 min: {1000 * b:.0f} ms (once a minute)")
st = tr.start(1800, 30.0)
t = time.perf_counter()
for i in range(120):
    tr.step(st, 1801 + i, 30.0)
c = time.perf_counter() - t
print(f"tracker step: {1000 * c / 120:.2f} ms per second")
with open(f"{common.os.path.dirname(common.HERE)}/out/trees_final_without_VW_Golf.pkl", "rb") as f:
    m = pickle.load(f)
F = legacy.ai_features(d[["ax", "ay", "az", "gx", "gy", "gz"]]).values
gps = d.gps_speed.values[::10].astype(float)
pm = practice.PracticeModels(m, gps, None)
t = time.perf_counter(); pm.correction(F, 1800); e = time.perf_counter() - t
print(f"practice outages (40 x 120 s, plain trees): {1000 * e:.0f} ms, once per outage")
