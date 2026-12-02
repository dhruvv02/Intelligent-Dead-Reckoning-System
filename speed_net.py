"""The deep speed model: a GRU that follows an outage second by second.

At each second it sees the features now, how they changed since the outage began, the road, the speed at
the start and the time elapsed. It only ever looks at the past. It predicts the speed change since the
start of the outage and how uncertain that is.
"""
import numpy as np
import torch
from torch import nn

import config

ROAD_SCALE = 1.0


class Scaler:
    """Robust scaling learned from training drives only."""

    def fit(self, F, road):
        self.f_mid, self.f_iqr = np.nanmedian(F, 0), np.nanpercentile(F, 75, 0) - np.nanpercentile(F, 25, 0) + 1e-3
        self.r_mid, self.r_iqr = np.nanmedian(road, 0), np.nanpercentile(road, 75, 0) - np.nanpercentile(road, 25, 0) + 1e-3
        return self


def make_inputs(F, road, start, length, v0, scaler):
    """Input rows for seconds start + 1 ... start + length. One row per second, using the past only."""
    now = np.arange(start + 1, start + length + 1)
    f = np.clip(np.nan_to_num((F[now] - scaler.f_mid) / scaler.f_iqr), -8, 8)
    f0 = np.clip(np.nan_to_num((F[start] - scaler.f_mid) / scaler.f_iqr), -8, 8)
    r = np.clip(np.nan_to_num((road[now] - scaler.r_mid) / scaler.r_iqr), -8, 8)
    r0 = np.clip(np.nan_to_num((road[start] - scaler.r_mid) / scaler.r_iqr), -8, 8)
    known = np.isfinite(road[now]).all(1, keepdims=True).astype(np.float32)
    n = len(now)
    return np.c_[f, f - f0, r, np.tile(r0, (n, 1)), known, np.full((n, 1), v0 / 30.0), (now - start)[:, None] / config.OUTAGE_S].astype(np.float32)


class SpeedNet(nn.Module):
    def __init__(self, n_inputs, hidden=128, layers=2, dropout=0.2):
        super().__init__()
        self.enter = nn.Sequential(nn.Linear(n_inputs, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True, dropout=dropout)
        self.out = nn.Linear(hidden, 2)

    def forward(self, x, state=None):
        h, state = self.gru(self.enter(x), state)
        o = self.out(h)
        return o[..., 0], o[..., 1].clamp(-4, 5), state       # speed change (m/s), log variance


def loss_fn(dv, log_var, target_dv, v0, distance_weight=1.0):
    """Gaussian likelihood per second, plus the error in distance so far, which is what navigation needs."""
    nll = 0.5 * (log_var + (dv - target_dv) ** 2 / log_var.exp()).mean()
    seconds = torch.arange(1, dv.shape[1] + 1, device=dv.device)[None]
    mean_speed_error = torch.cumsum((v0[:, None] + dv).clamp(min=0) - (v0[:, None] + target_dv), 1) / seconds
    return nll + distance_weight * nn.functional.smooth_l1_loss(mean_speed_error, torch.zeros_like(mean_speed_error))
