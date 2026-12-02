"""Puts a whole v16 system together for a stored drive, in one call."""
from pathlib import Path

import numpy as np

from .adapt import OwnCar, Practice
from .models import load_models
from .planner import SpeedStack
from .roads import road_track
from .run import DriveRun
from .settings import HZ, FilterSettings
from .track import Track
from .wheel import TyreTracker


def practice_road(d, map_path, source="frozen"):
    """Road features along the GPS track before an outage, for practice outages.

    "frozen" is exactly what v16 was tested with. It takes the road heading from the true heading, uses the whole true track if any GPS row is empty, and fills early seconds from later ones. A live phone can do none of these.
    "gps" uses only GPS up to that moment, as idr/live.py does. Keep "frozen" to reproduce v16 results.
    """
    if source == "gps":
        lat, lon = d["gps_lat"].values, d["gps_lon"].values
        return road_track(map_path, lat, lon, d["gps_course"].values, fill_back=False)
    if (d["gps_lat"].values != 0).all():
        return road_track(map_path, d["gps_lat"].values, d["gps_lon"].values, d["true_heading"].values)
    return road_track(map_path, d["true_lat"].values, d["true_lon"].values, d["true_heading"].values)


def speed_stack(base, practice=True, vibration=None, own=False, remembered_ratio=None, gps=None):
    tracker = TyreTracker(vibration, gps, remembered_ratio) if vibration is not None else None
    return SpeedStack(base, Practice(base, None) if practice else None, OwnCar(None) if own else None, tracker)


def build(d, model_path, map_dir=None, name=None, practice=True, vibration=None, high=None, remembered_ratio=None, save_at=(), obd=None, practice_road_source="frozen"):
    """A DriveRun for one stored drive. `vibration` is 100 Hz vertical vibration, `high` the per-second high-rate features for the own-car model, `obd` per-second vehicle speed."""
    base = load_models(model_path)
    gps = d["gps_speed"].values[::HZ].astype(float)
    map_path = Path(map_dir) / f"{name}.graphml" if map_dir is not None and name is not None else None
    series = practice_road(d, map_path, practice_road_source) if practice else None
    own = high is not None
    n = min(len(high), len(gps)) if own else None
    stack = speed_stack(base, practice, vibration, own, remembered_ratio, gps)
    return DriveRun(Track.from_frame(d), stack, FilterSettings(), save_at, map_path, obd, high[:n] if own else None, series)
