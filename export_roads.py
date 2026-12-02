"""Builds the phone's road map asset for the Phagwara and Jalandhar area, from the same roads and in the same edge order the map filter reads on the computer.

Two steps, because osmium and scipy live in different environments:
  out/venv_maps/bin/python export_roads.py graph PBF[,PBF2] WORK_FOLDER       (several extracts, comma-separated, for an area across a border)
  /usr/local/bin/python3 export_roads.py asset WORK_FOLDER OUT.bin
The phone code's tests compare against: /usr/local/bin/python3 export_roads.py vectors WORK_FOLDER OUT.txt
File, little-endian: "IDRR" v1, then int32 edges, nodes, points. Per edge: int32 u, int32 v, uint8 class speed, float32 limit (NaN if none), uint8 ways at the end, varint point count.
Then points as signed varint deltas from the previous point, in 1e-7 degrees, lat then lon. Geometry is what osmnx kept, or the two end nodes.
"""
import io
import struct
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]

import os

REGIONS = {                                # south, north, west, east; choose with IDR_REGION (default punjab, the first app's area)
    "punjab": (31.05, 31.50, 75.40, 75.95),        # Phagwara and Jalandhar
    "haryana": (28.35, 29.85, 75.85, 77.20),       # Rohtak, Jhajjar, Jind, Panipat (and Sonipat between them)
    "westup": (28.75, 30.42, 77.05, 78.20),        # Meerut, Muzaffarnagar, Saharanpur (Shamli, Baghpat, Roorkee inside the box)
}
NAME = os.environ.get("IDR_REGION", "punjab")
BOX = REGIONS[NAME]


def varint(out, value):
    while value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)


def zigzag(out, value):
    varint(out, (value << 1) ^ (value >> 63) if value < 0 else value << 1)


def parse(wkt):
    inner = wkt[wkt.index("(") + 1: wkt.rindex(")")]
    return [tuple(map(float, p.split())) for p in inner.split(",")]


def build_graph(pbf, work):
    import collections

    import build_maps
    c = build_maps.CORRIDOR
    cells = collections.defaultdict(set)
    for a in range(int(np.floor(BOX[0] / c)), int(np.floor(BOX[1] / c)) + 1):
        for b in range(int(np.floor(BOX[2] / c)), int(np.floor(BOX[3] / c)) + 1):
            cells[(a, b)].add(NAME)
    found = collections.defaultdict(dict)
    for one in pbf.split(","):                                 # ways of the same id from two extracts are the same way
        build_maps.Roads(cells, found).apply_file(one, locations=True, idx="flex_mem")
    build_maps.save_graph(NAME, found[NAME], work)


def write_asset(graphml, out):
    import networkx as nx
    from idr.roads import road_tags
    G = nx.read_graphml(graphml)
    edges = list(G.edges(data=True))                       # the order RoadGraph uses
    nid = {n: i for i, n in enumerate(G.nodes)}
    node_xy = {n: (float(d["x"]), float(d["y"])) for n, d in G.nodes(data=True)}
    head, pts, total, last_lat, last_lon = bytearray(), bytearray(), 0, 0, 0
    for u, v, data in edges:
        geometry = parse(data["geometry"]) if "geometry" in data else [node_xy[u], node_xy[v]]
        speed, limit = road_tags(data)
        ways = int(float(G.nodes[v].get("street_count", 2)))
        head += struct.pack("<iiBfB", nid[u], nid[v], int(speed), limit, min(ways, 255))
        varint(head, len(geometry))
        for lon, lat in geometry:
            a, b = round(lat * 1e7), round(lon * 1e7)
            zigzag(pts, a - last_lat)
            zigzag(pts, b - last_lon)
            last_lat, last_lon = a, b
        total += len(geometry)
    blob = b"IDRR" + struct.pack("<iiii", 1, len(edges), len(nid), total) + bytes(head) + bytes(pts)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_bytes(blob)
    print(f"{len(edges)} edges, {len(nid)} junctions, {total} points, {len(blob) / 1e6:.2f} MB")


def write_vectors(graphml, out):
    """Reference answers from the computer's RoadGraph and particle filter, on a fixed route with bends near Phagwara. Text, one row per line."""
    import math
    from idr.roads import LocalFrame, MapParticleFilter, RoadGraph
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    lat0, lon0 = 31.224, 75.771
    frame = LocalFrame(lat0, lon0)
    road = RoadGraph(str(graphml), frame)
    rng = np.random.default_rng(7)
    with open(out, "w") as f:
        f.write(f"origin {lat0} {lon0} {road.E}\n")
        for e in rng.integers(0, road.E, 500):
            s = float(rng.uniform(-5, road.length[e] + 5))
            x, y, b = road.locate(int(e), s)
            f.write(f"locate {e} {s!r} {float(x)!r} {float(y)!r} {float(b)!r}\n")
            s = float(np.clip(s, 0, road.length[e]))
            f.write("features " + f"{e} {s!r} " + " ".join(repr(float(v)) for v in road.features(int(e), s)) + "\n")
        near = np.flatnonzero(np.hypot(road.seg_x, road.seg_y) < 8000)
        for i in rng.choice(near, 300, replace=False):
            x, y = float(road.seg_x[i] + rng.uniform(-40, 40)), float(road.seg_y[i] + rng.uniform(-40, 40))
            heading, radius = float(rng.uniform(-math.pi, math.pi)), float(rng.choice([30.0, 60.0, 150.0]))
            found = road.start_candidates(x, y, heading, radius)
            f.write(f"search {x!r} {y!r} {heading!r} {radius!r} {len(found)}\n")
            for e, s, d in found:
                f.write(f"found {int(e)} {float(s)!r} {float(d)!r}\n")
        # A route with real bends. The longest shortest path among nearby ends, so it is not one straight road.
        graph = coo_matrix((road.length, (road.u, road.v)), shape=(road.nsucc.size, road.nsucc.size)).tocsr()
        starts = np.flatnonzero(road.limit != road.limit)
        begin = int(road.u[starts[np.argmin(np.hypot(*[(road.seg_x, road.seg_y)[k][np.searchsorted(road.seg_edge, starts)] for k in (0, 1)]))]])
        dist, pred = dijkstra(graph, indices=begin, return_predecessors=True)
        best, turning = None, -1.0
        for node in np.flatnonzero((dist > 1500) & (dist < 3000))[::7]:
            path = [int(node)]
            while path[-1] != begin:
                path.append(int(pred[path[-1]]))
            path.reverse()
            edges = _edges_between(road, path)
            turn = sum(abs(math.atan2(math.sin(a - b), math.cos(a - b))) for a, b in zip(road.edge_bearing[edges[1:]], road.end_bearing[edges[:-1]]))
            if turn > turning:
                best, turning = edges, turn
        speed, steps = 8.0, []
        offset = 0.0
        for e in best:
            s = offset
            while s < road.length[e]:
                steps.append((int(e), s))
                s += speed
            offset = s - road.length[e]
        noise = np.random.default_rng(11).normal(0, math.radians(5), len(steps))
        truth = [road.locate(e, s) for e, s in steps]
        heading = [float(t[2]) + float(n) for t, n in zip(truth, noise)]
        f.write(f"route {len(steps)} {speed} {turning!r}\n")
        for t, h in zip(truth, heading):
            f.write(f"step {float(t[0])!r} {float(t[1])!r} {h!r}\n")
        for label, scale, offset in (("exact", 1.0, 0.0), ("hard", 1.08, 8.0)):      # hard: speed reads 8% high and heading 8 degrees off, as on a poorly fitted phone
            means, finals = [], []
            for seed in range(30):
                pf = MapParticleFilter(road, float(truth[0][0]), float(truth[0][1]), heading[0] + math.radians(offset), 5.0, np.random.default_rng(seed))
                errors = []
                for t, h in zip(truth[1:], heading[1:]):
                    x, y = pf.step(speed * scale, h + math.radians(offset))
                    errors.append(math.hypot(x - float(t[0]), y - float(t[1])))
                means.append(float(np.mean(errors)))
                finals.append(errors[-1])
            f.write(f"python {label} {scale} {offset} {float(np.median(means))!r} {float(np.median(finals))!r} {float(np.max(means))!r}\n")
            print("route", len(steps), "s,", round(turning, 2), "rad of bends;", label, "python mean error", round(float(np.median(means)), 1), "m, final", round(float(np.median(finals)), 1), "m")


def _edges_between(road, path):
    """The shortest edge joining each pair of junctions on a path."""
    out = []
    for a, b in zip(path, path[1:]):
        options = road.succ[a][:road.nsucc[a]]
        options = options[road.v[options] == b]
        out.append(int(options[np.argmin(road.length[options])]))
    return np.array(out)


if __name__ == "__main__":
    if sys.argv[1] == "graph":
        Path(sys.argv[3]).mkdir(parents=True, exist_ok=True)
        build_graph(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "asset":
        write_asset(Path(sys.argv[2]) / f"{NAME}.graphml", sys.argv[3])
    else:
        write_vectors(Path(sys.argv[2]) / f"{NAME}.graphml", sys.argv[3])
