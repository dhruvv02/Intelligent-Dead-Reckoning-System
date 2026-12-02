"""Our own rides (app recordings) in the system's 10 Hz input format, with 100 Hz vertical vibration, using the app server's converter.
Truth is the same phone's GPS, so position errors of a few metres are not meaningful. usage: python3 rides_drives.py RIDES_DIR OUT_DIR VERT_DIR"""
import glob
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "idr_app" / "server"))
import numpy as np  # noqa: E402

import recordings  # noqa: E402

rides, out, vert_dir = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
for folder in sorted(glob.glob(f"{rides}/drive-*")):
    name = os.path.basename(folder)[len("drive-"):]
    meta = json.loads(Path(folder, "Metadata.json").read_text())
    key = f"REC__Drive__{name}__{meta.get('manufacturer', 'phone')}_{meta.get('model', '')}".replace("-", "_").replace(" ", "_")
    key = f"REC__Drive__{name}__{meta.get('manufacturer', 'phone')}_{meta.get('model', '').replace('-', '_')}"
    try:
        d, vertical, rate = recordings.convert(Path(folder))
    except Exception as e:
        print(name, "skipped:", e); continue
    d.to_pickle(f"{out}/{key}.pkl")
    np.save(f"{vert_dir}/{key}.npy", vertical)
    print(key, round(len(d) / 600, 1), "min", round(float(d.true_speed.mean()) * 3.6), "km/h", rate, "Hz")
