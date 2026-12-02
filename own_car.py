"""Blends the generic speed with a small model learned from this car's own last 10 minutes.

Before each outage, a small tree model learns speed from this phone's high-rate vibration and its real GPS speed.
Its speed change since the outage began is averaged with the generic prediction. Needs at least 5 minutes of history.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

HISTORY_S, MIN_HISTORY_S = 600, 300
OWN_WEIGHT = 0.5
RIDGE = 30.0


class OwnCarBlend:
    def __init__(self, models, high_rate_features, gps_speed_per_second, cnn_embeddings=None):
        self.models, self.A, self.gps, self.E = models, high_rate_features, gps_speed_per_second, cnn_embeddings
        self.key, self.own, self.weight = None, None, OWN_WEIGHT

    def __getattr__(self, name):
        if name.startswith("__") or name in ("models", "A", "gps", "E"):
            raise AttributeError(name)
        return getattr(self.models, name)

    def own_change(self, start):
        """Speed change since second `start`, for all following seconds, or None without enough history."""
        if self.key != start:
            self.key, self.own = start, None
            past = np.arange(max(start - HISTORY_S, 0), min(start + 1, len(self.A)))
            past = past[np.isfinite(self.gps[past])]
            if len(past) >= MIN_HISTORY_S and start + 1 < len(self.A):
                model = HistGradientBoostingRegressor(max_iter=60, learning_rate=0.1, max_leaf_nodes=7, min_samples_leaf=15, l2_regularization=1.0, random_state=0)
                model.fit(self.A[past], self.gps[past])
                ahead = np.arange(start, min(start + 400, len(self.A)))
                said = model.predict(self.A[ahead])
                self.own = said[1:] - said[0]
                if self.E is not None:                     # the waveform CNN, fitted to this car by ridge regression
                    known = past[np.isfinite(self.E[past]).all(1)]
                    if len(known) >= MIN_HISTORY_S and np.isfinite(self.E[start]).all():
                        mean, sd = self.E[known].mean(0), self.E[known].std(0) + 1e-3
                        X = (self.E[known] - mean) / sd
                        y = self.gps[known]
                        w = np.linalg.solve(X.T @ X + RIDGE * np.eye(X.shape[1]), X.T @ (y - y.mean()))
                        change = np.nan_to_num(((self.E[ahead[1:]] - mean) / sd - (self.E[[start]] - mean) / sd) @ w)
                        self.own = 0.5 * (self.own + change)
                        self.weight = 2.0 / 3.0            # generic, own trees and own CNN count equally
        return self.own

    def predict_anchored(self, F, start_row, v0, n_seconds, relative=False):
        speed, sigma = self.models.predict_anchored(F, start_row, v0, n_seconds, relative)
        change = self.own_change(start_row)
        if change is None:
            return speed, sigma
        m = min(len(speed), len(change))
        speed = speed.copy()
        speed[:m] = (1 - self.weight) * speed[:m] + self.weight * np.clip(v0 + change[:m], 0, None)
        return speed, sigma

    def predict_road_speed(self, F, start_row, t, v0, road_now, road_start, trust=1.0, relative=False):
        tree = self.models.predict_road_speed(F, start_row, t, v0, road_now, road_start, trust, relative)
        change = self.own_change(start_row)
        k = t - start_row - 1
        if change is None or k >= len(change):
            return tree
        return float((1 - self.weight) * tree + self.weight * max(v0 + trust * change[k], 0.0))
