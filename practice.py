"""Practice outages: test-time adaptation of the speed models, with no retraining.

Before an outage, pretend GPS was lost at up to N_PRACTICE moments in the last 10 minutes, run the models and compare with the GPS we really have.
The average difference by seconds since the anchor is how the models are wrong on this car and in this traffic right now. It is added to the real outage's
speeds, shrunk towards no change while practice is short. Skipped when GPS fixes are too rare to practise against. Past data only.
"""
import numpy as np
import pandas as pd

HISTORY_S, LENGTH_S, N_PRACTICE, SHRINK_N, MIN_SPEED, MIN_PRACTICE = 600, 120, 40, 10.0, 3.0, 5
MIN_FIX_RATE = 0.3                         # fixes per second: with rarer GPS, held speed is too old to practise against


def from_practice(real, predicted):
    """Correction by seconds since the anchor from practice outages."""
    real, predicted = np.asarray(real), np.asarray(predicted)
    return len(real) / (len(real) + SHRINK_N) * pd.Series((real - predicted).mean(0)).rolling(15, center=True, min_periods=1).mean().values


class PracticeModels:
    def __init__(self, models, gps_speed_per_second, road_track=None):
        self.models, self.gps, self.road = models, np.asarray(gps_speed_per_second, float), road_track
        self.cache, self.road_cache = {}, {}
        self.tracker_covers = None                         # set if a wheel tracker runs on top: it takes over fast outages
        self.fix_second = np.r_[False, np.diff(self.gps) != 0]

    def __getattr__(self, name):
        if name.startswith("__") or name in ("models", "gps", "road", "cache", "road_cache", "tracker_covers", "fix_second"):
            raise AttributeError(name)
        return getattr(self.models, name)

    def skip(self, start):
        if self.tracker_covers is not None and self.tracker_covers(start):
            return True
        return self.fix_second[max(start - HISTORY_S, 0):start].mean() < MIN_FIX_RATE if start > 0 else True

    def road_correction(self, F, start):
        """As correction(), for the road-aware trees, with the road along the GPS track before the outage."""
        if self.skip(start):
            return None
        if start in self.road_cache:
            return self.road_cache[start]
        found = None
        model = getattr(self.models, "anchored_road", None)
        if self.road is not None and model is not None:
            low, high = max(start - HISTORY_S, 10), min(start, len(F) - 1, len(self.road) - 1) - LENGTH_S - 1
            if high > low:
                c = np.arange(low, high)
                c = c[np.isfinite(self.gps[c]) & (self.gps[c] > MIN_SPEED)]
                if len(c) >= MIN_PRACTICE:
                    pick = np.random.default_rng(start).choice(c, min(N_PRACTICE, len(c)), replace=False)
                    real, said = [], []
                    for a in pick:
                        a = int(a)
                        t = np.arange(a + 1, a + 1 + LENGTH_S)
                        rows = np.c_[F[t], F[t] - F[a], np.full(LENGTH_S, self.gps[a]), t - a, self.road[t], np.tile(self.road[a], (LENGTH_S, 1))]
                        real.append(self.gps[t])
                        said.append(np.clip(self.gps[a] + model.predict(rows), 0, None))
                    found = from_practice(real, said)
        self.road_cache[start] = found
        return found

    def correction(self, F, start):
        """Speed correction for 1..LENGTH_S seconds after the anchor, or None without enough practice."""
        if self.skip(start):
            return None
        if start in self.cache:
            return self.cache[start]
        low, high = max(start - HISTORY_S, 10), min(start, len(F) - 1) - LENGTH_S - 1
        found = None
        if high > low:
            c = np.arange(low, high)
            c = c[np.isfinite(self.gps[c]) & (self.gps[c] > MIN_SPEED)]
            if len(c) >= MIN_PRACTICE:
                pick = np.random.default_rng(start).choice(c, min(N_PRACTICE, len(c)), replace=False)
                found = from_practice([self.gps[a + 1:a + 1 + LENGTH_S] for a in pick], [self.models.predict_anchored(F, int(a), float(self.gps[a]), LENGTH_S)[0] for a in pick])
        self.cache[start] = found
        return found

    def predict_anchored(self, F, start_row, v0, n_seconds, relative=False):
        speed, sigma = self.models.predict_anchored(F, start_row, v0, n_seconds, relative)
        c = self.correction(F, start_row)
        if c is None or relative:
            return speed, sigma
        m = min(len(speed), len(c))
        out = speed.copy()
        out[:m] = np.clip(speed[:m] + c[:m], 0, None)
        return out, sigma

    def predict_road_speed(self, F, start_row, t, v0, road_now, road_start, trust=1.0, relative=False):
        value = self.models.predict_road_speed(F, start_row, t, v0, road_now, road_start, trust, relative)
        c = self.road_correction(F, start_row)
        c = self.correction(F, start_row) if c is None else c
        i = t - start_row - 1
        if c is None or relative or not 0 <= i < len(c):
            return value
        return max(value + trust * float(c[i]), 0.0)


def install_self_check_override(legacy):
    """Practice already measures how the models do on this car, so the older self-check does not also hold speed or switch models."""
    if hasattr(legacy.DriveRun, "_practice_plain_choice"):
        return
    legacy.DriveRun._practice_plain_choice = legacy.DriveRun.speed_choice

    def speed_choice(self, row, seed=0, n_pairs=300):
        inner = self.models
        for _ in range(4):
            if isinstance(inner, PracticeModels):
                return "normal", 1.0
            inner = getattr(inner, "__dict__", {}).get("models")
            if inner is None:
                break
        return legacy.DriveRun._practice_plain_choice(self, row, seed, n_pairs)
    legacy.DriveRun.speed_choice = speed_choice
