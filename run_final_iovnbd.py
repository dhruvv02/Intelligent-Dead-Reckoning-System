"""Final IO-VNBD run with the choices kept on the validation drives. Results go to out/final_iovnbd, not idr_output.

Kept: the guarded compass vote, the stop detector self-check, and training on the six-phone drives as well.
The planned route hint is reported separately, because it needs navigation to be active. Own-car learning needs
high-rate data, so it cannot apply to IO-VNBD's 10 Hz files.
Run this once. Its test results must not be used to choose settings.
"""
import glob
import os
import time

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import config
import engine_v11
import idr_all_in_one_new as legacy

RESULTS = config.OUT / "final_iovnbd"
RESULTS.mkdir(exist_ok=True)
link = RESULTS / "drives.pkl"
if not link.exists():
    os.symlink(config.DRIVES_FILE, link)

legacy.OUT_DIR = RESULTS                   # maps stay where they are: MAP_DIR is unchanged
legacy.SHOW_PLOTS = False
engine_v11.install()                       # guarded compass vote and stop detector self-check
engine_v11.install_gravity_yaw()           # gyro axis from gravity before calibration, if the sensors share axes

# every training also learns from the six-phone drives. IO-VNBD drives stay split by recording, as before.
extra_F, extra_v, extra_names, extra_roads = [], [], [], {}
for path in sorted(glob.glob(str(config.OUT / "hirate" / "*.npz"))):
    name = os.path.basename(path)[:-4]
    if name.split("__")[3] in ("iPhone_15_Pro_Max", "Galaxy_S10", "Mi_11"):
        with np.load(path, allow_pickle=False) as z:
            F, v = z["F"], z["v"]
        v = pd.Series(v).interpolate(limit=3).values
        keep = np.isfinite(v)
        extra_F.append(F[keep])
        extra_v.append(v[keep])
        extra_names += [name] * int(keep.sum())
        extra_roads[name] = np.full((keep.sum() + 1, legacy.N_ROAD_FEATURES), np.nan, dtype=np.float32)
columns = pd.read_pickle(config.DATASET_FILE)["columns"]
extra_X = pd.DataFrame(np.vstack(extra_F), columns=columns)
extra_y, extra_names = np.concatenate(extra_v), np.array(extra_names)
legacy.recording = (lambda original: lambda n: "_".join(n.split("__")[:3]) if "__" in n else original(n))(legacy.recording)
plain_fit = legacy.SpeedModels.fit


def fit_with_extra(self, X, y, names, roads=None):
    both_roads = {**roads, **extra_roads} if roads is not None else None
    return plain_fit(self, pd.concat([X, extra_X[X.columns]], ignore_index=True), np.r_[y, extra_y], np.r_[names, extra_names], both_roads)


legacy.SpeedModels.fit = fit_with_extra

start = time.time()
drives = {k: d for k, d in legacy.step1_load().items() if k not in legacy.STATIONARY_DRIVES}
report = [legacy.step2_speed_model(drives), legacy.step3_tunnels(drives, legacy.GPS_MODES), legacy.step4_independent(drives)]
report.append(legacy.accuracy_report())
(RESULTS / "summary.txt").write_text("\n".join(report))
print(report[-1])
print(f"ALL DONE in {(time.time() - start) / 60:.1f} min.")
