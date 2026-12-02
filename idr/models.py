"""The trained speed models: speed, its uncertainty, stop probability and the anchored models that follow the speed change after an outage starts."""
import pickle

import numpy as np

from .settings import ANCHOR_MAX_S


def log_features(F):
    return np.log(np.abs(F) + 1e-3).astype(np.float32)


def anchored_rows(F, v, t, a, relative=False):
    """Input rows of the anchored model: features at t, change since anchor a, speed at a, seconds since a. Relative rows use only each feature's ratio to its value at a."""
    if relative:
        L = log_features(F)
        return np.c_[L[t] - L[a], v[a], t - a]
    return np.c_[F[t], F[t] - F[a], v[a], t - a]


class SpeedModels:
    """Holds the fitted trees. Fields come from the saved file."""

    def predict(self, X):
        X = X[self.columns]
        speed = np.clip(self.speed.predict(X), 0, None)
        sigma = self.sigma_scale * np.exp(self.sigma.predict(X))
        p_stop = self.stop.predict_proba(X)[:, 1]
        return speed, sigma, p_stop

    def anchored_change(self, F, start, t, v0, relative=False):
        """Predicted speed for seconds `t` (an array), before any correction, and its sigma."""
        if relative:
            L = log_features(F[[start] + t.tolist()])
            speed = np.clip(v0 + self.relative.predict(np.c_[L[1:] - L[0], np.full(len(t), v0), t - start]), 0, None)
        else:
            speed = np.clip(v0 + self.anchored.predict(np.c_[F[t], F[t] - F[start], np.full(len(t), v0), t - start]), 0, None)
        return speed, self.anchored_sigma[np.minimum(t - start, ANCHOR_MAX_S)]

    def road_speed(self, F, start, t, v0, road_now, road_start, trust=1.0, relative=False):
        """Speed for one second, given the road the map filter thinks the car is on."""
        if relative:
            L = log_features(F[[t, start]])
            row = np.r_[L[0] - L[1], v0, t - start, road_now, road_start][None, :]
            return float(max(v0 + trust * self.relative_road.predict(row)[0], 0.0))
        row = np.r_[F[t], F[t] - F[start], v0, t - start, road_now, road_start][None, :]
        return float(max(v0 + trust * self.anchored_road.predict(row)[0], 0.0))


class _Unpickler(pickle.Unpickler):
    """The saved files name the class in the original single-file system."""

    def find_class(self, module, name):
        if name == "SpeedModels":
            return SpeedModels
        return super().find_class(module, name)


def load_models(path):
    with open(path, "rb") as f:
        return _Unpickler(f).load()
