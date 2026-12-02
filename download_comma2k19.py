"""Downloads comma2k19 (MIT licence, about 95 GB) to the T7. Safe to stop and rerun: finished chunks are kept,
partial chunks continue, and each chunk is checked against its published size.
usage: python3 download_comma2k19.py /Volumes/T7/idr_data/comma2k19 [connections]
One connection is the default: on 3 Nov, 16 connections gave 1.2 MB/s in total against 3.3 MB/s for one.
A connection slows to about 0.3 MB/s after a minute and a new one recovers, so curl reconnects below 1 MB/s for 15 s."""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = sys.argv[1]
API = "https://huggingface.co/api/datasets/commaai/comma2k19/tree/main/raw_data"
BASE = "https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/"


def fetch(item):
    name, size = item
    path = os.path.join(ROOT, name)
    for attempt in range(5000):
        if os.path.exists(path) and os.path.getsize(path) == size:
            return f"{name} complete, {size / 1e9:.2f} GB"
        subprocess.run(["curl", "-sSLf", "--http1.1", "-C", "-", "--speed-time", "15", "--speed-limit", "1000000", BASE + name, "-o", path], stderr=subprocess.DEVNULL)
        if os.path.exists(path) and os.path.getsize(path) > size:   # should not happen: start this chunk again
            os.remove(path)
        time.sleep(2)
    return f"{name} NOT complete after many tries"


os.makedirs(ROOT, exist_ok=True)
listing = json.loads(subprocess.run(["curl", "-sSLf", API], capture_output=True, check=True).stdout)
items = sorted(((os.path.basename(x["path"]), x["size"]) for x in listing if x["path"].endswith(".zip")), key=lambda x: int(x[0].split("_")[1][:-4]))
print(len(items), "chunks,", round(sum(s for _, s in items) / 1e9, 1), "GB", flush=True)
with ThreadPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 1) as pool:
    for line in pool.map(fetch, items):
        print(line, flush=True)
