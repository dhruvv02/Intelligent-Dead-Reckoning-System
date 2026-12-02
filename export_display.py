"""Builds the phone's display map: every road and lane to DRAW on the live screen, cut into small tiles (display only, never used by the engine).

Why: the engine's road map (export_roads.py) keeps driveable roads only, and OpenStreetMap itself misses many village lanes in rural India.
The display map adds, for drawing:
  1. every OpenStreetMap highway way in the area, including farm tracks, service lanes, paths and footways (village galis are often mapped so);
  2. Microsoft's satellite-detected roads (ms_roads.py, ODbL) where no OpenStreetMap road lies within MATCH_M: the lanes OSM never mapped.
Tiles of TILE_DEG degrees (about 11 km), each in the same "IDRR" v1 layout as roads.bin, so the phone's MapRoads reads them with the same code.
In a tile, every line has its own id as both u and v (no junctions: these are drawing lines), and the class byte says what it is:
  OSM road classes keep their export_roads codes (CLASS_SPEED: 31 motorway ... 12 unclassified, 9 residential, 5 service / living street),
  3 = farm or field track, 2 = path or footway, 1 = detected from satellite images (Microsoft), not in OpenStreetMap.

Two steps (pyosmium and scipy live in different environments):
  out/venv_maps/bin/python export_display.py osm PBF[,PBF2] WORK.npz REGION[,REGION2]
  /usr/local/bin/python3 export_display.py tiles WORK.npz MS_FOLDER OUT_FOLDER REGION[,REGION2]"""
import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
from export_roads import REGIONS, varint, zigzag

TILE_DEG = 0.1
MATCH_M = 15.0                 # a detected road this close to an OSM line is the same road
STEP_M = 8.0                   # spacing of the points compared
MIN_NEW_M = 25.0               # shorter new pieces are noise
SKIP = {"abandoned", "construction", "proposed", "planned", "razed", "platform", "elevator", "escalator", "corridor", "bus_guideway",
        "raceway", "no", "rest_area", "services", "steps", "bus_stop", "emergency_bay", "disused", "dismantled", "via_ferrata"}
PATHS = {"path", "footway", "pedestrian", "bridleway", "cycleway"}


def code_of(kind):
    from idr.settings import CLASS_SPEED
    if kind == "track":
        return 3
    if kind in PATHS:
        return 2
    return CLASS_SPEED.get(kind, 12)


def boxes(names):
    return [REGIONS[n] for n in names.split(",")]


def collect_osm(pbfs, out, names):
    """Every highway way with a point in the boxes: points (1e-7 degrees) and class code. Ways of the same id in two extracts are kept once."""
    import osmium
    bx = boxes(names)
    found = {}

    class H(osmium.SimpleHandler):
        def way(self, w):
            kind = w.tags.get("highway")
            if kind is None or kind in SKIP or w.id in found:
                return
            try:
                pts = [(n.lat, n.lon) for n in w.nodes]
            except osmium.InvalidLocationError:
                return
            if len(pts) < 2 or not any(s <= a <= n and we <= b <= e for a, b in pts for s, n, we, e in bx):
                return
            found[w.id] = (pts, code_of(kind))

    for p in pbfs.split(","):
        H().apply_file(p, locations=True, idx="flex_mem")
    lat, lon, start, cls = [], [], [0], []
    for pts, c in found.values():
        a = np.array(pts)
        lat.append(np.round(a[:, 0] * 1e7).astype(np.int32))
        lon.append(np.round(a[:, 1] * 1e7).astype(np.int32))
        start.append(start[-1] + len(a))
        cls.append(c)
    np.savez_compressed(out, lat=np.concatenate(lat), lon=np.concatenate(lon), start=np.array(start, np.int64), cls=np.array(cls, np.uint8))
    print(f"{len(cls)} OSM ways, {start[-1]} points")


def to_xy(lat, lon):
    """Degrees to metres on one plane for the whole area (scale error under 2 % across it, fine for a 15 m match)."""
    k = 111_320.0
    return np.c_[lon * 1e-7 * k * math.cos(math.radians(29.4)), lat * 1e-7 * k]


def densify(xy):
    """Points along a line every STEP_M or less, with the index of the original segment each came from."""
    d = np.hypot(*np.diff(xy, axis=0).T)
    out = [xy[:1]]
    for i, length in enumerate(d):
        n = max(int(math.ceil(length / STEP_M)), 1)
        t = (np.arange(1, n + 1) / n)[:, None]
        out.append(xy[i] + t * (xy[i + 1] - xy[i]))
    return np.vstack(out)


def new_pieces(ms_xy, tree):
    """Parts of a detected line farther than MATCH_M from every OSM line, as point arrays (metres), each extended by one point to meet the road."""
    p = densify(ms_xy)
    d, _ = tree.query(p, distance_upper_bound=MATCH_M)
    far = ~np.isfinite(d)
    out = []
    i = 0
    while i < len(p):
        if not far[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(p) and far[j + 1]:
            j += 1
        a, b = max(i - 1, 0), min(j + 1, len(p) - 1)
        piece = p[a:b + 1]
        if np.hypot(*np.diff(piece, axis=0).T).sum() >= MIN_NEW_M:
            out.append(piece)
        i = j + 1
    return out


def from_xy(xy):
    k = 111_320.0
    return np.round(xy[:, 1] / k * 1e7).astype(np.int64), np.round(xy[:, 0] / (k * math.cos(math.radians(29.4))) * 1e7).astype(np.int64)


def write_tile(path, lines):
    """lines: list of (id, class, lat array, lon array) in 1e-7 degrees."""
    head, pts, total, last_lat, last_lon = bytearray(), bytearray(), 0, 0, 0
    for ident, c, la, lo in lines:
        head += struct.pack("<iiBfB", ident, ident, int(c), float("nan"), 0)
        varint(head, len(la))
        for a, b in zip(la.tolist(), lo.tolist()):
            zigzag(pts, a - last_lat)
            zigzag(pts, b - last_lon)
            last_lat, last_lon = a, b
        total += len(la)
    Path(path).write_bytes(b"IDRR" + struct.pack("<iiii", 1, len(lines), 0, total) + bytes(head) + bytes(pts))


def make_tiles(work, ms_folder, out, names):
    from scipy.spatial import cKDTree
    z = np.load(work)
    lat, lon, start, cls = z["lat"], z["lon"], z["start"], z["cls"]
    lines = [(int(cls[k]), lat[start[k]:start[k + 1]].astype(np.int64), lon[start[k]:start[k + 1]].astype(np.int64)) for k in range(len(cls))]
    xy_all = to_xy(lat, lon)
    dense = np.vstack([densify(xy_all[start[k]:start[k + 1]]) for k in range(len(cls))])
    tree = cKDTree(dense)
    print(f"OSM: {len(lines)} ways, {len(dense)} comparison points")
    added_m, seen_m = 0.0, 0.0
    for name in names.split(","):
        m = np.load(f"{ms_folder}/ms_{name}.npz")
        mla, mlo, ms = m["lat"], m["lon"], m["start"]
        mxy = to_xy(mla, mlo)
        for k in range(len(ms) - 1):
            xy = mxy[ms[k]:ms[k + 1]]
            seen_m += np.hypot(*np.diff(xy, axis=0).T).sum()
            for piece in new_pieces(xy, tree):
                la, lo = from_xy(piece)
                lines.append((1, la, lo))
                added_m += np.hypot(*np.diff(piece, axis=0).T).sum()
    print(f"detected roads: {seen_m / 1000:.0f} km seen, {added_m / 1000:.0f} km not in OSM added")
    bx = boxes(names)
    tiles = {}
    for ident, (c, la, lo) in enumerate(lines):
        keys = set(zip((np.floor(la * 1e-7 / TILE_DEG)).astype(int).tolist(), (np.floor(lo * 1e-7 / TILE_DEG)).astype(int).tolist()))
        for key in keys:
            ts, tw = key[0] * TILE_DEG, key[1] * TILE_DEG
            if any(ts <= n and ts + TILE_DEG >= s and tw <= e and tw + TILE_DEG >= w for s, n, w, e in bx):
                tiles.setdefault(key, []).append((ident, c, la, lo))
    Path(out).mkdir(parents=True, exist_ok=True)
    total = 0
    for (i, j), group in tiles.items():
        p = Path(out) / f"{i}_{j}.bin"
        write_tile(p, group)
        total += p.stat().st_size
    km = {}
    for c, la, lo in lines:
        xy = to_xy(la, lo)
        km[c] = km.get(c, 0.0) + np.hypot(*np.diff(xy, axis=0).T).sum() / 1000
    print(f"{len(tiles)} tiles, {total / 1e6:.1f} MB; km by class: " + ", ".join(f"{c}: {v:.0f}" for c, v in sorted(km.items())))


if __name__ == "__main__":
    if sys.argv[1] == "osm":
        collect_osm(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        make_tiles(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
