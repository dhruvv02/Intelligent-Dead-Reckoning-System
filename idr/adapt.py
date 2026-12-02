"""Corrections learned on this car just before an outage, from recent GPS: practice outages and a small own-car model. Past data only, no retraining of the main trees."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HISTORY_S, LENGTH_S, N_PRACTICE, SHRINK_N, MIN_SPEED, MIN_PRACTICE = 600, 120, 40, 10.0, 3.0, 5
MIN_FIX_RATE = 0.3                         # fixes per second: with rarer GPS, held speed is too old to practise against
OWN_HISTORY_S, OWN_MIN_HISTORY_S, OWN_WEIGHT, OWN_AHEAD_S = 600, 300, 0.5, 400


def from_practice(real, predicted):
    """Correction by seconds since the anchor from practice outages, shrunk towards none while practice is short."""
    real, predicted = np.asarray(real), np.asarray(predicted)
    return len(real) / (len(real) + SHRINK_N) * pd.Series((real - predicted).mean(0)).rolling(15, center=True, min_periods=1).mean().values


class Practice:
    """Pretends GPS was lost at up to N_PRACTICE moments in the last 10 minutes and compares the models with the GPS we really have."""

    def __init__(self, models, source):
        self.models, self.source = models, source          # source gives gps(), F() and road_series(), each as known so far
        self.cache, self.road_cache = {}, {}
        self.tracker_covers = None                         # a wheel tracker takes over fast outages

    def skip(self, start):
        if self.tracker_covers is not None and self.tracker_covers(start):
            return True
        if start <= 0:
            return True
        gps = self.source.gps()
        part = gps[:start + 1] if len(gps) > start else gps
        fix_second = np.r_[False, np.diff(part) != 0]
        return fix_second[max(start - HISTORY_S, 0):start].mean() < MIN_FIX_RATE

    def _picks(self, start, limit):
        gps = self.source.gps()
        low, high = max(start - HISTORY_S, 10), limit - LENGTH_S - 1
        if high <= low:
            return None
        c = np.arange(low, high)
        c = c[np.isfinite(gps[c]) & (gps[c] > MIN_SPEED)]
        return np.random.default_rng(start).choice(c, min(N_PRACTICE, len(c)), replace=False) if len(c) >= MIN_PRACTICE else None

    def road_correction(self, start):
        """For the road-aware trees, with the road along the GPS track before the outage."""
        if self.skip(start):
            return None
        if start not in self.road_cache:
            found, road, F, gps = None, self.source.road_series(), self.source.F(), self.source.gps()
            model = getattr(self.models, "anchored_road", None)
            if road is not None and model is not None:
                pick = self._picks(start, min(start, len(F) - 1, len(road) - 1))
                if pick is not None:
                    real, said = [], []
                    for a in pick:
                        a = int(a)
                        t = np.arange(a + 1, a + 1 + LENGTH_S)
                        rows = np.c_[F[t], F[t] - F[a], np.full(LENGTH_S, gps[a]), t - a, road[t], np.tile(road[a], (LENGTH_S, 1))]
                        real.append(gps[t])
                        said.append(np.clip(gps[a] + model.predict(rows), 0, None))
                    found = from_practice(real, said)
            self.road_cache[start] = found
        return self.road_cache[start]

    def correction(self, start):
        """Speed correction for 1..LENGTH_S seconds after the anchor, or None without enough practice."""
        if self.skip(start):
            return None
        if start not in self.cache:
            found, F, gps = None, self.source.F(), self.source.gps()
            pick = self._picks(start, min(start, len(F) - 1))
            if pick is not None:
                t = lambda a: np.arange(a + 1, a + 1 + LENGTH_S)
                found = from_practice([gps[int(a) + 1:int(a) + 1 + LENGTH_S] for a in pick], [self.models.anchored_change(F, int(a), t(int(a)), float(gps[int(a)]))[0] for a in pick])
            self.cache[start] = found
        return self.cache[start]


class OwnCar:
    """A small model learned from this phone's high-rate vibration and its real GPS speed. Its speed change since the anchor is averaged with the generic prediction. Needs 5 minutes of history."""

    def __init__(self, source):
        self.source = source                               # source gives high() and gps(), as known so far
        self.key, self.model, self.base, self.block = None, None, 0.0, {}

    def prepare(self, start):
        if self.key == start:
            return
        self.key, self.model, self.block = start, None, {}
        A, gps = self.source.high(), self.source.gps()
        past = np.arange(max(start - OWN_HISTORY_S, 0), min(start + 1, len(A)))
        past = past[np.isfinite(gps[past])]
        if len(past) >= OWN_MIN_HISTORY_S and start + 1 < len(A):
            model = HistGradientBoostingRegressor(max_iter=60, learning_rate=0.1, max_leaf_nodes=7, min_samples_leaf=15, l2_regularization=1.0, random_state=0)
            model.fit(A[past], gps[past])
            self.model, self.base = model, float(model.predict(A[[start]])[0])

    def change(self, start, k):
        """Speed change at k + 1 seconds after the anchor, or None."""
        self.prepare(start)
        row = start + 1 + k
        if self.model is None or row >= start + OWN_AHEAD_S:
            return None
        if row not in self.block:
            A = self.source.high()
            if row >= len(A):
                return None
            rows = np.arange(row, min(start + OWN_AHEAD_S, len(A)))
            self.block.update(zip(rows.tolist(), self.model.predict(A[rows]).tolist()))
        return self.block[row] - self.base
