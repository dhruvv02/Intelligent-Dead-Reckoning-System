"""Speed from turns: in a turn, lateral acceleration = speed * turn rate, so a short regression of one on the other gives speed.

The phone's axes are not the car's, so `lateral_axis` first learns which horizontal direction is sideways, from GPS speed before the outage.
No training on any car is involved.
"""
import numpy as np
import pandas as pd

HZ = 10


def horizontal(acc, gyro):
    """Turn rate about gravity and the acceleration in the horizontal plane, in a fixed pair of phone-based horizontal axes."""
    g = pd.DataFrame(acc).rolling(10 * HZ, min_periods=HZ).mean().bfill().values       # past only
    up = -g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
    linear = acc - g
    flat = linear - (linear * up).sum(1, keepdims=True) * up
    x = np.cross(up, np.array([0.31, 0.57, 0.76]))
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
    y = np.cross(up, x)
    return (gyro * up).sum(1), np.c_[(flat * x).sum(1), (flat * y).sum(1)]


def lateral_axis(a_flat, rate, gps_speed, rows):
    """Unit vector in the horizontal plane along which acceleration follows speed * turn rate, and how well it does."""
    target = gps_speed[rows] * rate[rows]
    target = target - target.mean()
    a = a_flat[rows] - a_flat[rows].mean(0)
    if target @ target < 1e-3:
        return None, 0.0
    w = a.T @ target / (target @ target)
    size = np.linalg.norm(w)
    if size < 1e-6:
        return None, 0.0
    n = w / size
    return n, float(np.corrcoef(a @ n, target)[0, 1])


def speed_from_turn(a_lat, rate, window=30, min_rate=0.08, min_r=0.6):
    """Per 10 Hz row, from the last `window` rows: speed from the regression, or NaN when no clear turn. Past only."""
    s = pd.Series(rate)
    a = pd.Series(a_lat)
    mean_r, mean_a = s.rolling(window).mean(), a.rolling(window).mean()
    cov = (s * a).rolling(window).mean() - mean_r * mean_a
    var_r = (s * s).rolling(window).mean() - mean_r ** 2
    var_a = (a * a).rolling(window).mean() - mean_a ** 2
    through_zero = (s * a).rolling(window).sum() / (s * s).rolling(window).sum()      # bias free only if both start near zero
    r = cov / np.sqrt(np.maximum(var_r * var_a, 1e-12))
    strong = s.abs().rolling(window).max() >= min_rate
    v = through_zero.where(strong & (r.abs() >= min_r) & (through_zero > 0))
    return v.values
