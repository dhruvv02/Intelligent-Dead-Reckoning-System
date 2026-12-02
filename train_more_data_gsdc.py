"""Copy of train_more_data.py that can also add GSDC 2023 traces (env GSDC_GLOB, e.g. /Volumes/T7/idr_data/gsdc_drives/GSDC__Street__*.pkl), with roads from GSDC_MAPS.
Trains the trees on IO-VNBD's training drives plus the six-phone drives, for validation on IO-VNBD's validation drives.
Three of the five phones with GPS are used per drive, so the six-phone data does not swamp IO-VNBD.
usage: python3 train_more_data.py OUT.pkl [car_to_leave_out or -] [comma drive folder ...]
Each comma session counts as its own drive, because the truth jumps across a missing minute."""
import glob
import os
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import config
import idr_all_in_one_new as legacy

PHONES = ["iPhone_15_Pro_Max", "Galaxy_S10", "Mi_11"]
LEAVE_OUT = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None     # a car left out of training, to be tested on later
COMMA_FOLDERS = sys.argv[3:]
COMMA_MAPS = Path("/Volumes/T7/idr_data/comma_maps")
MIN_SESSION_ROWS = 2000                                    # shorter pieces hold no 120 s anchor pairs worth keeping
drives = {k: d for k, d in pd.read_pickle(config.DRIVES_FILE).items() if k not in legacy.STATIONARY_DRIVES and k not in legacy.VALIDATION_DRIVES}
roads = {n: legacy.road_track(n, d) for n, d in drives.items()}
extra = {}
for path in sorted(glob.glob("/Volumes/T7/idr_data/drives10hz/[!.]*.pkl")):
    LEAVE_RECS = [r for r in os.environ.get("LEAVE_RECS", "").split(",") if r]       # exp47: recordings kept out (all phones), for vehicle calibration tests
    if os.path.basename(path)[:-4].split("__")[3] in PHONES and (LEAVE_OUT is None or LEAVE_OUT not in path) and not any(r + "__" in path for r in LEAVE_RECS):
        d = pd.read_pickle(path)
        extra[os.path.basename(path)[:-4]] = d[["ax", "ay", "az", "gx", "gy", "gz", "true_speed", "true_lat", "true_lon", "true_heading", "gps_speed"]]
print(len(drives), "IO-VNBD drives +", len(extra), "six-phone drives,", round(sum(len(d) for d in extra.values()) / 36000, 1), "h extra", flush=True)
all_drives = {**drives, **extra}

# road features for the six-phone drives. All phones in a recording share one route, so it is computed once.
io_maps, legacy.MAP_DIR = legacy.MAP_DIR, Path("/Volumes/T7/idr_data/maps")
per_recording = {}
for n, d in extra.items():
    recording = "__".join(n.split("__")[:3])
    if recording not in per_recording:
        per_recording[recording] = legacy.road_track(recording, d)
    track = per_recording[recording]
    want = len(d) // legacy.HZ + 1
    roads[n] = track[:want] if len(track) >= want else np.vstack([track, np.tile(track[-1], (want - len(track), 1))])
legacy.MAP_DIR = COMMA_MAPS
comma_columns = ["ax", "ay", "az", "gx", "gy", "gz", "true_speed", "true_lat", "true_lon", "true_heading", "gps_speed"]
for folder in COMMA_FOLDERS:
    for path in sorted(glob.glob(f"{folder}/[!.]*.pkl")):
        key = os.path.basename(path)[:-4]
        whole = pd.read_pickle(path)
        for session, part in whole.groupby("session"):
            if len(part) >= MIN_SESSION_ROWS:
                part = part[comma_columns].reset_index(drop=True)
                name = f"{key}__{session}"
                extra[name] = part
                roads[name] = legacy.road_track("__".join(key.split("__")[:3]), part)
GSDC_GLOB = os.environ.get("GSDC_GLOB")
if GSDC_GLOB:
    legacy.MAP_DIR = Path(os.environ.get("GSDC_MAPS", "/Volumes/T7/idr_data/gsdc_maps"))
    for path in sorted(glob.glob(GSDC_GLOB)):
        key = os.path.basename(path)[:-4]
        part = pd.read_pickle(path)[comma_columns].reset_index(drop=True)
        extra[key] = part
        roads[key] = legacy.road_track("__".join(key.split("__")[:3]), part)
    print("GSDC pieces added:", sum(k.startswith("GSDC") for k in extra), flush=True)
print(len(extra), "extra pieces,", round(sum(len(d) for d in extra.values()) / 36000, 1), "h in all", flush=True)
all_drives = {**drives, **extra}
legacy.MAP_DIR = io_maps
legacy.recording = (lambda original: lambda n: "_".join(n.split("__")[:3]) if "__" in n else original(n))(legacy.recording)
X, y, names = legacy.training_table(all_drives)
if os.environ.get("AUG"):                                  # exp54: vibration-level augmentation (lab/exp52_trend_aug.py), copies grouped with their recording
    sys.path.insert(0, str(Path(__file__).resolve().parent / "lab"))
    import exp36_variants
    exp36_variants.I.recording = legacy.recording
    X, y, names, roads = exp36_variants.augment_table(X, y, names, roads)
    legacy.recording = exp36_variants.I.recording
    print("augmented rows", len(y), flush=True)
models = legacy.SpeedModels().fit(X, y, names, roads)
models.gyro_prior = legacy.learn_gyro_prior(drives)
with open(sys.argv[1], "wb") as f:
    pickle.dump(models, f)
print("saved", sys.argv[1])
