"""How many OSM traffic signals lie around our city drives? usage: <python with osmium> count_signals.py PBF LAT0 LAT1 LON0 LON1"""
import sys

import osmium

pbf, la0, la1, lo0, lo1 = sys.argv[1], *map(float, sys.argv[2:6])


class H(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.n = 0

    def node(self, n):
        if n.tags.get("highway") == "traffic_signals" and la0 <= n.location.lat <= la1 and lo0 <= n.location.lon <= lo1:
            self.n += 1


h = H()
h.apply_file(pbf)
print("traffic signals in box:", h.n)
