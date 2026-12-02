"""Downloads only the useful part of the Smartphone-in-Vehicle Multisensor dataset (CC BY 4.0).
Safe to stop and rerun: finished files are skipped and partial files continue from where they stopped.

    python3 download_dataset.py --to /Volumes/T7/idr_data --dry-run     shows what it would fetch
    python3 download_dataset.py --to /Volumes/T7/idr_data               first set: RTK, OBD, 2 iPhones, 2 Android
    python3 download_dataset.py --to /Volumes/T7/idr_data --all-phones  all six phones
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "InterestingITS/smartphone_in_vehicle_multisensor"
LIST_URL = f"https://huggingface.co/api/datasets/{REPO}/tree/main?recursive=1&expand=false"
FILE_URL = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
IPHONE_FILES = {"Accelerometer.csv", "Gravity.csv", "Gyroscope.csv", "Magnetometer.csv", "Location.csv", "Metadata.csv"}
ANDROID_FILES = {"TotalAcceleration.csv", "Gyroscope.csv", "Magnetometer.csv", "Location.csv", "Metadata.csv"}
FIRST_SET = {"iPhone_8_Plus", "iPhone_15_Pro_Max", "Galaxy_S10", "Mi_15"}
ALL_PHONES = FIRST_SET | {"Galaxy_Z_Fold5", "Mi_11"}


def list_files():
    url, files = LIST_URL, []
    while url:
        with tempfile.NamedTemporaryFile("r") as headers:
            page = subprocess.run(["curl", "-sSLf", "--retry", "5", "-D", headers.name, url], capture_output=True, check=True).stdout
            files += json.loads(page)
            match = re.search(r'<([^>]+)>;\s*rel="next"', headers.read())
        url = match.group(1) if match else None
    return [(f["path"], f["size"]) for f in files if f.get("type") == "file"]


def wanted(path, phones):
    parts = path.split("/")
    if len(parts) < 5:
        return False
    folder, name = parts[3], parts[-1]
    if folder in ("Ground_Truth", "OBD-II"):
        return name.endswith(".csv")
    if folder not in phones:
        return False
    return name in (IPHONE_FILES if folder.startswith("iPhone") else ANDROID_FILES)


def fetch(item, root):
    path, size = item
    target = root / path
    if target.exists() and target.stat().st_size == size:
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(["curl", "-sSLf", "--retry", "5", "-C", "-", FILE_URL + path, "-o", str(target)]).returncode
    return 0 if done == 0 and target.stat().st_size == size else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--to", required=True, help="folder on the external drive")
    ap.add_argument("--all-phones", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    root = Path(a.to)
    phones = ALL_PHONES if a.all_phones else FIRST_SET
    items = [f for f in list_files() if wanted(f[0], phones)]
    left = [f for f in items if not ((root / f[0]).exists() and (root / f[0]).stat().st_size == f[1])]
    print(f"{len(items)} files, {sum(f[1] for f in items) / 1e9:.1f} GB in total; {len(left)} files, {sum(f[1] for f in left) / 1e9:.1f} GB still to fetch")
    if a.dry_run:
        return
    if not root.parent.exists():
        sys.exit(f"{root.parent} is not available. Is the drive plugged in?")
    root.mkdir(exist_ok=True)
    done, failed = 0, 0
    with ThreadPoolExecutor(a.workers) as pool:
        for result in pool.map(lambda f: fetch(f, root), left):
            done += 1
            failed += result
            if done % 20 == 0 or done == len(left):
                print(f"{done}/{len(left)} files, {failed} failed", flush=True)
    print("All done." if not failed else f"{failed} files failed. Run the same command again to retry them.")


if __name__ == "__main__":
    main()
