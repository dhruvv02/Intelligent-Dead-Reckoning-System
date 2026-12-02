"""Per-second data for each drive: AI features, road features and true speed. Built once, then cached."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

import config
import idr_all_in_one_new as legacy


def build_dataset():
    drives = pd.read_pickle(config.DRIVES_FILE)
    data = {}
    for name, drive in drives.items():
        if name in legacy.STATIONARY_DRIVES:
            continue
        features = legacy.ai_features(drive)
        road = legacy.road_track(name, drive)
        n = min(len(features), len(road), len(drive["true_speed"].values[::legacy.HZ]))
        data[name] = {"F": features.values[:n].astype(np.float32), "road": road[:n],
                      "v": drive["true_speed"].values[::legacy.HZ][:n].astype(np.float32),
                      "recording": legacy.recording(name)}
        columns = list(features.columns)
    pd.to_pickle({"drives": data, "columns": columns}, config.DATASET_FILE)
    return data, columns


def load_dataset():
    if config.DATASET_FILE.exists():
        saved = pd.read_pickle(config.DATASET_FILE)
        return saved["drives"], saved["columns"]
    return build_dataset()


def start_candidates(drive):
    """Seconds where the car is moving and a full outage still fits before the drive ends."""
    last = max(len(drive["v"]) - config.OUTAGE_S - 1, 0)
    return np.where(drive["v"][:last] > config.MIN_START_SPEED)[0]


def usable(drive):
    return len(start_candidates(drive)) > 0


def split_names(data, seed=0):
    """Validation drives never train the model. Whole recordings are kept aside for early stopping."""
    train = [n for n in data if n not in legacy.VALIDATION_DRIVES and usable(data[n])]
    recordings = sorted({data[n]["recording"] for n in train})
    rng = np.random.default_rng(seed)
    held = set(rng.choice(recordings, max(1, int(config.INNER_VAL_SHARE * len(recordings))), replace=False))
    return ([n for n in train if data[n]["recording"] not in held],
            [n for n in train if data[n]["recording"] in held],
            [n for n in data if n in legacy.VALIDATION_DRIVES])


def stack_folds(data, n_folds=3, seed=11):
    """Training drives in folds by recording: each base model is trained without one fold, to predict it fairly."""
    train = [n for n in data if n not in legacy.VALIDATION_DRIVES and usable(data[n])]
    recordings = sorted({data[n]["recording"] for n in train})
    np.random.default_rng(seed).shuffle(recordings)
    return [[n for n in train if data[n]["recording"] in recordings[k::n_folds]] for k in range(n_folds)]


def level_columns(columns):
    """True for features that scale with vibration strength, which differs between phones and mounts."""
    return np.array([not any(word in c for word in ("band", "share", "centre")) for c in columns])
