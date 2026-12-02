"""Road maps for each six-phone recording, from a Geofabrik extract: the same driveable roads and 1.5 km corridor as v10.

usage: <python with osmium and osmnx> build_maps.py /Volumes/T7/idr_data/maps/china-latest.osm.pbf /Volumes/T7/idr_data/drives10hz /Volumes/T7/idr_data/maps
"""
import collections
import glob
import os
import sys
from xml.sax.saxutils import quoteattr

import numpy as np
import osmium
import osmnx as ox
import pandas as pd

CORRIDOR = 0.014                           # half-width in degrees, as in v10's maps
EXCLUDE = {"abandoned", "bridleway", "bus_guideway", "construction", "corridor", "cycleway", "elevator", "escalator", "footway", "no", "path", "pedestrian", "planned", "platform", "proposed", "raceway", "razed", "rest_area", "service", "services", "steps", "track"}
BAD_ACCESS = {"private", "no"}
KEEP = ("highway", "maxspeed", "lanes", "name", "oneway", "ref", "junction", "bridge", "tunnel", "access", "width")


class Roads(osmium.SimpleHandler):
    def __init__(self, cells, out):
        super().__init__()
        self.cells, self.out = cells, out

    def way(self, w):
        kind = w.tags.get("highway")
        if kind is None or kind in EXCLUDE or w.tags.get("area") == "yes" or w.tags.get("access") in BAD_ACCESS or w.tags.get("motor_vehicle") == "no":
            return
        try:
            points = [(n.ref, n.lat, n.lon) for n in w.nodes]
        except osmium.InvalidLocationError:
            return
        who = set()
        for _, lat, lon in points:
            who |= self.cells.get((int(np.floor(lat / CORRIDOR)), int(np.floor(lon / CORRIDOR))), set())
        if who:
            tags = {k: w.tags.get(k) for k in KEEP if w.tags.get(k) is not None}
            for name in who:
                self.out[name][w.id] = (points, tags)


def save_graph(name, ways, out):
    """One drive's roads as out/name.graphml, in the form the map filter reads."""
    xml, seen = f"{out}/{name}.osm", {}
    for points, _ in ways.values():
        seen.update({r: (a, b) for r, a, b in points})
    with open(xml, "w") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osm version="0.6">\n')
        for r, (a, b) in seen.items():
            f.write(f'<node id="{r}" lat="{a:.7f}" lon="{b:.7f}" version="1"></node>\n')
        for wid, (points, tags) in ways.items():
            nds = "".join(f'<nd ref="{r}"/>' for r, _, _ in points)
            tg = "".join(f"<tag k={quoteattr(k)} v={quoteattr(v)}/>" for k, v in tags.items())
            f.write(f'<way id="{wid}" version="1">{nds}{tg}</way>\n')
        f.write("</osm>\n")
    G = ox.graph_from_xml(xml, bidirectional=False, simplify=True, retain_all=True)
    ox.save_graphml(G, f"{out}/{name}.graphml")
    os.remove(xml)
    print(name, len(G.nodes), "nodes", len(G.edges), "road pieces,", sum("tunnel" in t for _, t in ways.values()), "tunnel ways", flush=True)


def main():
    pbf, drives, out = sys.argv[1:4]
    cells = collections.defaultdict(set)
    tracks = {}
    for path in sorted(glob.glob(f"{drives}/*.pkl")):
        recording = "__".join(os.path.basename(path)[:-4].split("__")[:3])
        if recording in tracks:
            continue
        tracks[recording] = pd.read_pickle(path)[["true_lat", "true_lon"]]
        t = tracks[recording]
        lat, lon = np.floor(t.true_lat.values[::50] / CORRIDOR).astype(int), np.floor(t.true_lon.values[::50] / CORRIDOR).astype(int)
        for a, b in set(zip(lat, lon)):
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    cells[(a + i, b + j)].add(recording)
    print(len(tracks), "recordings,", len(cells), "map cells", flush=True)
    found = collections.defaultdict(dict)
    Roads(cells, found).apply_file(pbf, locations=True, idx="flex_mem")
    for name, ways in found.items():
        save_graph(name, ways, out)


if __name__ == "__main__":
    main()
