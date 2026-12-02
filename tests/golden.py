"""The numbers v16 must keep. Runs the real system on three fixed drives and compares every outage with a saved copy, so no clean-up can quietly change a result.
usage: python3 tests/golden.py save                writes tests/golden_v16.csv
       python3 tests/golden.py                     checks the original system against it, exits 1 on any difference
       python3 tests/golden.py --engine package    checks the clean engine in idr/ against it"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
os.environ["NAV_PER_DRIVE"] = "6"
os.environ["OMP_NUM_THREADS"] = "1"

import pandas as pd  # noqa: E402

import config  # noqa: E402

FILE = HERE / "golden_v16.csv"
DRIVES = ("VW_Golf__Urban_Road__recording_1__Mi_11", "VW_Passat__Highway__recording_1__iPhone_8_Plus", "VW_Golf__Expressway__recording_1__Mi_11")
V16 = dict(V11=True, OWNSTOP=True, ANCHOR=True, TYRE=True, PRACTICE=True, PRACTICE_KEEP_CHECK=True, CARRY=True, OWN=True, MODELS=str(config.OUT / "trees_final_without_{car}.pkl"))
TOLERANCE_M = 0.05                         # results are stored to 0.1 m


PACKAGE = "--engine" in sys.argv and sys.argv[sys.argv.index("--engine") + 1] == "package"
DRIVE_DIR = os.environ.get("NAV_DRIVES", f"{config.T7}/drives10hz")
MAP_DIR = os.environ.get("NAV_MAPS", f"{config.T7}/maps")


def job(key):
    path = f"{DRIVE_DIR}/{key}.pkl"
    if PACKAGE:
        from idr import harness
        rows = harness.job(path, V16["MODELS"], MAP_DIR, int(os.environ["NAV_PER_DRIVE"]), config.OUT / "hirate")
        if "idr_all_in_one_new" in sys.modules:
            raise RuntimeError("the clean engine must not load the original single file")
        return rows
    import test_sixphone_nav as nav
    return nav.job((path, V16))


def run():
    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(job, DRIVES), [])
    return pd.DataFrame(rows)[["drive", "phone", "start", "tunnel_s", "method", "distance_m", "error_m"]].sort_values(["drive", "phone", "start", "tunnel_s", "method"], ignore_index=True)


def main():
    now = run()
    if sys.argv[1:2] == ["save"]:
        now.to_csv(FILE, index=False)
        print("saved", len(now), "results")
        return 0
    want = pd.read_csv(FILE, dtype={"drive": str})
    if len(now) != len(want):
        print(f"FAIL: {len(now)} results, expected {len(want)}")
        return 1
    for c in ("drive", "phone", "method"):
        if not (now[c].astype(str).values == want[c].astype(str).values).all():
            print("FAIL: different outages in", c)
            return 1
    gap = (now.error_m - want.error_m).abs()
    print(f"{len(now)} results, largest difference {gap.max():.2f} m")
    if gap.max() > TOLERANCE_M:
        print(json.dumps(now[gap > TOLERANCE_M].head(5).to_dict("records"), default=str))
        return 1
    print("OK: identical to v16")
    return 0


if __name__ == "__main__":
    sys.exit(main())
