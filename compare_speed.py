"""Same validation outages, same start speed: deep models against the current trees, on distance driven.
usage: python3 compare_speed.py gru_0 gru_1 gru_2   (several names of one kind form an ensemble)"""
import pickle
import sys

import numpy as np
import pandas as pd
import torch

import config
import data as dataset
import idr_all_in_one_new as legacy  # noqa: F401  needed to load the saved tree models
from speed_net import SpeedNet, make_inputs


def load_net(tag):
    c = torch.load(config.OUT / f"{tag}.pt", weights_only=False)
    net = SpeedNet(c["n_inputs"], c["hidden"])
    net.load_state_dict(c["state"])
    return net.eval(), c


def main():
    tags = sys.argv[1:]
    drives, columns = dataset.load_dataset()
    _, _, val = dataset.split_names(drives)
    with open(config.HGB_BASELINE_FILE, "rb") as f:
        hgb = pickle.load(f)
    order = [columns.index(c) for c in hgb.columns]
    nets = [load_net(t) for t in tags]
    rng, rows = np.random.default_rng(7), []
    for name in val:
        d = drives[name]
        moving = dataset.start_candidates(d)
        if len(moving) < 30:
            continue
        Fh = d["F"][:, order]
        for s in rng.choice(moving, 30, replace=False):
            s, v0 = int(s), float(d["v"][s])
            true = d["v"][s + 1:s + config.OUTAGE_S + 1]
            guess = {"hold speed": np.full(config.OUTAGE_S, v0),
                     "trees": hgb.predict_anchored(Fh, s, v0, config.OUTAGE_S)[0],
                     "trees + road": np.array([hgb.predict_road_speed(Fh, s, t, v0, d["road"][t], d["road"][s]) for t in range(s + 1, s + config.OUTAGE_S + 1)])}
            ens = []
            for net, c in nets:
                road = d["road"] if c["use_road"] else np.full_like(d["road"], np.nan)
                x = torch.from_numpy(make_inputs(d["F"], road, s, config.OUTAGE_S, v0, c["scaler"]))[None]
                with torch.no_grad():
                    ens.append(np.clip(v0 + net(x)[0][0].numpy(), 0, None))
            if ens:
                deep = np.mean(ens, 0)
                guess["deep ensemble" if len(ens) > 1 else "deep"] = deep
                guess["blend trees + road, deep"] = 0.5 * (guess["trees + road"] + deep)
                guess["blend trees, deep"] = 0.5 * (guess["trees"] + deep)
            for method, g in guess.items():
                for L in (30, 60, 120):
                    rows.append(dict(drive=name, method=method, L=L, dist=true[:L].sum(), err=abs(g[:L].sum() - true[:L].sum()), signed=g[:L].sum() - true[:L].sum(), speed_mae=np.abs(g[:L] - true[:L]).mean()))
    r = pd.DataFrame(rows)
    r = r[r.dist > 20]
    r["pct"] = 100 * r.err / r.dist
    t = r.groupby(["method", "L"], sort=False).apply(lambda q: pd.Series(dict(median=q.pct.median(), total=100 * q.err.sum() / q.dist.sum(), under10=100 * (q.pct < 10).mean(), bias=100 * q.signed.sum() / q.dist.sum())), include_groups=False).round(2)
    print(t.unstack("L").to_string())


if __name__ == "__main__":
    main()
