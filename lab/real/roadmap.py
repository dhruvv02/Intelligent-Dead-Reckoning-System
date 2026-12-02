"""Reads the phone's road map asset, for plots and distance checks. Returns one array of (lat, lon) points per one-way road piece."""
import struct

import numpy as np


def read(path):
    b = open(path, "rb").read()
    assert b[:4] == b"IDRR"
    _, edges, _, _ = struct.unpack_from("<iiii", b, 4)
    pos = 20
    size = struct.calcsize("<iiBfB")
    counts = []

    def varint(p):
        value, shift = 0, 0
        while True:
            x = b[p]
            p += 1
            value |= (x & 127) << shift
            shift += 7
            if x < 128:
                return value, p

    for _ in range(edges):
        pos += size
        n, pos = varint(pos)
        counts.append(n)
    out, lat, lon = [], 0, 0
    for n in counts:
        pts = np.empty((n, 2))
        for i in range(n):
            a, pos = varint(pos)
            c, pos = varint(pos)
            lat += (a >> 1) ^ -(a & 1)
            lon += (c >> 1) ^ -(c & 1)
            pts[i] = lat * 1e-7, lon * 1e-7
        out.append(pts)
    return out
