"""Exports the speed trees to a compact file the phone reads. Each node takes 6 bytes: feature, right child offset with the missing-value direction in its top bit, and a float32 threshold or leaf value.
Thresholds round down to float32, so a float32 input takes the same branch as in sklearn. usage: python3 export_forest.py [out/trees_final.pkl] [OUT.bin]"""
import struct
import sys
from pathlib import Path

import numpy as np

import config  # noqa: F401  sets the import path
from idr.models import load_models

MODELS = ("speed", "sigma", "stop", "anchored", "anchored_road", "relative", "relative_road")
LEAF = 255


def floor32(x):
    """The largest float32 at or below x."""
    y = np.float32(x)
    return y if float(y) <= x else np.nextafter(y, np.float32(-np.inf))


def tree_bytes(nodes):
    """One tree in pre-order, so the left child is always the next node."""
    out, offsets, order = [], {}, []
    stack = [0]
    while stack:
        i = stack.pop()
        offsets[i] = len(order)
        order.append(i)
        if not nodes[i]["is_leaf"]:
            stack.append(int(nodes[i]["right"]))
            stack.append(int(nodes[i]["left"]))
    for i in order:
        n = nodes[i]
        if n["is_leaf"]:
            out.append(struct.pack("<BBf", LEAF, 0, float(n["value"])))
        else:
            assert not n["is_categorical"]
            right = offsets[int(n["right"])] - offsets[i]
            assert 0 < right < 128 and int(n["feature_idx"]) < LEAF and offsets[int(n["left"])] == offsets[i] + 1
            out.append(struct.pack("<BBf", int(n["feature_idx"]), right | (128 if n["missing_go_to_left"] else 0), float(floor32(float(n["num_threshold"])))))
    return len(order), b"".join(out)


def export(models, path):
    b = bytearray(b"IDRF1")
    b += struct.pack("<H", len(models.columns))
    for c in models.columns:
        s = c.encode()
        b += struct.pack("<B", len(s)) + s
    b += struct.pack("<d", models.sigma_scale)
    b += struct.pack("<H", len(models.anchored_sigma)) + np.asarray(models.anchored_sigma, "<f4").tobytes()
    b += np.asarray(models.gyro_prior, "<f8").tobytes()
    for name in MODELS:
        m = getattr(models, name)
        assert m._preprocessor is None and all(len(it) == 1 for it in m._predictors)
        b += struct.pack("<dH", float(np.ravel(m._baseline_prediction)[0]), len(m._predictors))
        for it in m._predictors:
            count, data = tree_bytes(it[0].nodes)
            b += struct.pack("<H", count) + data
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(bytes(b))
    return len(b)


class Flat:
    """Python copy of the phone's evaluator, to check the rounding against sklearn."""

    def __init__(self, m):
        self.base = float(np.ravel(m._baseline_prediction)[0])
        self.trees = []
        for it in m._predictors:
            n = it[0].nodes
            self.trees.append((n["feature_idx"], np.array([floor32(float(t)) for t in n["num_threshold"]]), n["missing_go_to_left"], n["left"], n["right"], n["is_leaf"], n["value"].astype(np.float32)))

    def predict(self, X):
        X = X.astype(np.float32)
        out = np.full(len(X), self.base)
        rows = np.arange(len(X))
        for feat, thr, miss, left, right, leaf, value in self.trees:
            at = np.zeros(len(X), int)
            live = ~leaf[at]
            while live.any():
                r = rows[live]
                x = X[r, feat[at[r]]]
                go_left = np.where(np.isnan(x), miss[at[r]], x <= thr[at[r]])
                at[r] = np.where(go_left, left[at[r]], right[at[r]])
                live = ~leaf[at]
            out += value[at]
        return out


def check(models):
    """Largest difference from sklearn on real feature rows from one recorded drive."""
    import pandas as pd
    from idr.features import ai_features
    d = pd.read_pickle(sorted(Path("/Volumes/T7/idr_data/drives10hz").glob("VW_Golf__Urban_Road__recording_1__Mi_11.pkl"))[0]).iloc[:18000]
    F = ai_features(d[["ax", "ay", "az"]].values, d[["gx", "gy", "gz"]].values)[models.columns].values
    F32 = F.astype(np.float32)
    v = d["gps_speed"].values[::10].astype(float)
    rng = np.random.default_rng(0)
    t = rng.integers(130, len(F), 1500)
    a = t - rng.integers(1, 121, len(t))
    road = rng.normal(10, 5, (len(t), 5)).astype(np.float32)
    road[::7, 1] = np.nan
    from idr.models import anchored_rows
    A = anchored_rows(F32, v, t, a)
    R = anchored_rows(F32, v, t, a, relative=True)
    sets = dict(speed=F, sigma=F, stop=F, anchored=A, anchored_road=np.c_[A, road, road], relative=R, relative_road=np.c_[R, road, road])
    worst = {}
    for name in MODELS:
        m, X = getattr(models, name), sets[name]
        ours = Flat(m).predict(X)
        theirs = m._raw_predict(X.astype(np.float64)).ravel()
        worst[name] = float(np.abs(ours - theirs).max())
    return worst


if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else str(config.OUT / "trees_final.pkl")
    target = sys.argv[2] if len(sys.argv) > 2 else str(config.PROJECT / "idr_app/android/app/src/main/assets/live/forest.bin")
    models = load_models(source)
    print("bytes", export(models, target), target)
    print("largest difference from sklearn", check(models))
