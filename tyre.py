"""Older experiments import the wheel tracker from here. The code itself is in idr/wheel.py."""
import numpy as np

import config  # noqa: F401  sets the import path
from idr.wheel import BACKGROUND_S, FMAX, FMIN, FS, HARMONICS, PAD, RATIO_GRID, SPEEDS, TyreTracker, calibrate, comb, flat_spectrogram  # noqa: F401


class TyreModels:
    """Wraps the speed models so that an outage's speeds go through the tracker. Everything else passes through to the wrapped models."""

    def __init__(self, models, tracker):
        self.models, self.tracker = models, tracker
        self.state, self.key, self.last = None, None, -1

    def __getattr__(self, name):
        if name.startswith("__") or name in ("models", "tracker", "state", "key", "last"):
            raise AttributeError(name)
        return getattr(self.models, name)

    def predict_anchored(self, F, start_row, v0, n_seconds, relative=False):
        speed, sigma = self.models.predict_anchored(F, start_row, v0, n_seconds, relative)
        state = self.tracker.start(start_row, v0)
        tracked = np.array([self.tracker.step(state, start_row + 1 + i, s) for i, s in enumerate(speed)])
        return tracked, sigma

    def predict_road_speed(self, F, start_row, t, v0, road_now, road_start, trust=1.0, relative=False):
        tree = self.models.predict_road_speed(F, start_row, t, v0, road_now, road_start, trust, relative)
        if self.key != (start_row, v0) or t <= self.last:
            self.state, self.key = self.tracker.start(start_row, v0), (start_row, v0)
        self.last = t
        return self.tracker.step(self.state, t, tree)


def install_self_check_override(legacy):
    """When the wheel signal is calibrated and the car is fast, the tracker needs the trees' full values, so the self-check does not hold speed."""
    if hasattr(legacy.DriveRun, "_tyre_plain_choice"):
        return
    legacy.DriveRun._tyre_plain_choice = legacy.DriveRun.speed_choice

    def speed_choice(self, row, seed=0, n_pairs=300):
        m = self.models
        if isinstance(m, TyreModels) and m.tracker.ratio(row // legacy.HZ) is not None and self.d["gps_speed"].values[row] >= TyreTracker.GATE:
            return "normal", 1.0
        return legacy.DriveRun._tyre_plain_choice(self, row, seed, n_pairs)
    legacy.DriveRun.speed_choice = speed_choice
