"""Final IO-VNBD run of v18 = v17 + road-aided heading (lab/exp87_road_heading.py: while the map guesses agree on one road and the car moves, the road
direction corrects the filter heading; chosen on development data only, 10 Nov: pooled -0.98 over IO validation, comma 2-5 and our rides).
Results go to out/final_v18. Everything else as run_final_v17.py (v17 = frozen v16 + Gated Analog Speed Matching). Everything else as run_final_v16.py:

Kept: the guarded compass vote, the stop detector self-check, gravity axis with GPS-turn gate and gyro bias, own stop, good anchor, map carry-forward,
practice outages, and training on the six-phone drives as well. The wheel tracker needs 100 Hz vibration, and these files are 10 Hz.
Comma is not in this training, as it cost a little on IO-VNBD's validation drives.
The planned route hint is reported separately, because it needs navigation to be active. Own-car learning needs
high-rate data, so it cannot apply to IO-VNBD's 10 Hz files.
Run this once. Its test results must not be used to choose settings.
"""
import glob
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import config
import engine_v11
import idr_all_in_one_new as legacy
import practice

os.environ.setdefault("EXP_ANALOG_HISTORY", "900")
sys.path.insert(0, str(config.HERE / "lab"))
import exp58_analog  # noqa: E402
exp58_analog.install(0.05, 1.0, 0.6)                 # v17: after practice outages, as in the development runs

RESULTS = config.OUT / "final_v18"
RESULTS.mkdir(exist_ok=True)
link = RESULTS / "drives.pkl"
if not link.exists():
    os.symlink(config.DRIVES_FILE, link)

legacy.OUT_DIR = RESULTS                   # maps stay where they are: MAP_DIR is unchanged
legacy.SHOW_PLOTS = False
engine_v11.install()                       # guarded compass vote and stop detector self-check
engine_v11.install_gravity_yaw()           # gyro axis from gravity before calibration, if the sensors share axes
engine_v11.install_own_stop()
engine_v11.install_good_anchor()
engine_v11.install_carry_forward()
import exp87_road_heading  # noqa: E402
exp87_road_heading.install()               # v18: after every engine_v11 hook, so its road_direction wrapper is the outermost
plain_init = legacy.DriveRun.__init__


def init_with_practice(self, drive, models, settings, save_at=(), road_name=None):
    """Practice outages on every run, with the road along the GPS track before the outage. Practice keeps the older self-check."""
    on_gps = drive.copy()
    if (on_gps.gps_lat != 0).all():
        on_gps["true_lat"], on_gps["true_lon"] = on_gps["gps_lat"], on_gps["gps_lon"]
    road = legacy.road_track(road_name, on_gps) if road_name else None
    plain_init(self, drive, practice.PracticeModels(models, drive["gps_speed"].values[::legacy.HZ].astype(float), road), settings, save_at, road_name)


legacy.DriveRun.__init__ = init_with_practice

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
