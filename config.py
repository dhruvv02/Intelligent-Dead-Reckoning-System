"""Paths, data splits and settings shared by the advanced work."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUT = HERE / "out"
T7 = os.environ.get("IDR_DATA", "/Volumes/T7/idr_data")     # where the datasets live; set IDR_DATA to move them
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(PROJECT))           # lets us reuse the v10 system for features, maps and tests

DRIVES_FILE = PROJECT / "idr_output" / "drives.pkl"
DATASET_FILE = OUT / "dataset.pkl"
HGB_BASELINE_FILE = OUT / "hgb_baseline.pkl"

OUTAGE_S = 120                             # the model follows an outage for this many seconds
MIN_START_SPEED = 3.0                      # m/s: outages are tested while the car is moving
INNER_VAL_SHARE = 0.15                     # share of training recordings kept aside for early stopping
