"""Vertical vibration at 100 Hz for every comma drive, one file per drive, lined up second by second with the drive's 10 Hz frame.
usage: python3 lab/comma_vibration.py"""
import glob
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor

import common
import numpy as np

import comma_drives

OUT = f"{common.T7}/comma_vert"


def chunk(k):
    folder = f"{common.T7}/comma_drives" if k == 1 else f"{common.T7}/comma_drives_c{k}"
    done = 0
    with zipfile.ZipFile(f"{common.T7}/comma2k19/Chunk_{k}.zip") as z:
        parts = [n.split("/") for n in z.namelist() if n.endswith("global_pose/frame_times")]
        drives = {}
        for p in parts:
            drives.setdefault(p[1], []).append(int(p[2]))
        for drive, minutes in drives.items():
            car, date = drive.split("|")
            key = f"comma_{car[:8]}__highway__{date}__EON"
            if not os.path.exists(f"{folder}/{key}.pkl"):
                continue
            pieces = []
            for run in comma_drives.minute_runs(sorted(minutes)):
                folders = [f"{parts[0][0]}/{drive}/{m}" for m in run]
                ta, a = comma_drives.read_series(z, folders, "IMU/accelerometer")
                ty, _ = comma_drives.read_series(z, folders, "IMU/gyro")
                tf, _, _ = comma_drives.read_pose(z, folders)
                start, end = max(ta[0], ty[0], tf[0]), min(ta[-1], ty[-1], tf[-1])
                n = int(round((end - start) * 10))                  # as many 10 Hz rows as the drive frame
                _, vert, _ = common.linear_vertical(ta, a)
                first = int(round((start - ta[0]) * common.FS))
                pieces.append(vert[first:first + n * 10].astype(np.float32))
            np.save(f"{OUT}/{key}.npy", np.concatenate(pieces))
            done += 1
    return k, done


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        for r in pool.map(chunk, range(1, 11)):
            print(r, flush=True)
