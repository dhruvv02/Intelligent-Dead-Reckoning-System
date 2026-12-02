"""Speed from the trees and the deep ensemble together. Used by the full system in place of the trees alone.

The trees do better late in an outage and the deep models early, so the average should beat either.
The relative model, used for phones unlike the training ones, stays tree-only.
"""
import numpy as np
import torch

import config
from speed_net import SpeedNet, make_inputs


class BlendedModels:
    def __init__(self, trees, tags, tree_weight=0.5):
        self.trees, self.tree_weight, self.saved = trees, tree_weight, []
        for tag in tags:
            self.saved.append(torch.load(config.OUT / f"{tag}.pt", weights_only=False))

    def __getattr__(self, name):
        if name.startswith("__") or name in ("trees", "saved", "tree_weight"):
            raise AttributeError(name)
        return getattr(self.trees, name)

    def __getstate__(self):
        return {"trees": self.trees, "tree_weight": self.tree_weight, "saved": self.saved}

    def __setstate__(self, state):
        self.__dict__.update(state)

    def _nets(self):
        if "nets" not in self.__dict__:
            torch.set_num_threads(1)
            self.nets = []
            for c in self.saved:
                net = SpeedNet(c["n_inputs"], c["hidden"])
                net.load_state_dict(c["state"])
                self.nets.append((net.eval(), c["scaler"]))
            self.cache_key, self.cache = None, None
        return self.nets

    def deep_speed(self, F, start, v0, n):
        """Deep ensemble speed for the n seconds after start, remembered for the rest of the outage."""
        nets = self._nets()
        key = (id(F), start, round(float(v0), 4))
        if self.cache_key != key or len(self.cache) < n:
            road = np.full((len(F), 5), np.nan, dtype=np.float32)
            length = max(n, config.OUTAGE_S + 30)
            length = min(length, len(F) - 1 - start)
            out = []
            with torch.no_grad():
                for net, scaler in nets:
                    x = torch.from_numpy(make_inputs(F, road, start, length, float(v0), scaler))[None]
                    out.append(net(x)[0][0].numpy())
            self.cache_key, self.cache = key, np.clip(v0 + np.mean(out, 0), 0, None)
        return self.cache[:n]

    def predict_anchored(self, F, start_row, v0, n_seconds, relative=False):
        speed, sigma = self.trees.predict_anchored(F, start_row, v0, n_seconds, relative)
        if relative:
            return speed, sigma
        deep = self.deep_speed(F, start_row, v0, len(speed))
        return self.tree_weight * speed + (1 - self.tree_weight) * deep, sigma

    def predict_road_speed(self, F, start_row, t, v0, road_now, road_start, trust=1.0, relative=False):
        tree = self.trees.predict_road_speed(F, start_row, t, v0, road_now, road_start, trust, relative)
        if relative:
            return tree
        deep = self.deep_speed(F, start_row, v0, t - start_row)[-1]
        return float(max(self.tree_weight * tree + (1 - self.tree_weight) * (v0 + trust * (deep - v0)), 0.0))
