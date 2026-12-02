"""Downloads Microsoft's satellite-detected roads (microsoft/RoadDetections, ODbL) for the app's areas only.

Source: the country-partitioned GeoParquet mirror on Source Cooperative (nlebovits/microsoft-ml-road-detections). The India file is 775 MB, but it is
ordered along a space-filling curve with a bounding box per row group, so reading only the row groups that touch our boxes fetches about 53 MB.
Each row is one detected road piece (a line, no road class, no names, no one-way), from Bing aerial imagery. These fill in village lanes that
OpenStreetMap never mapped. They are used for drawing the map on the phone only, never by the positioning engine (no junctions to trust).

usage: python3 ms_roads.py OUT_FOLDER            writes OUT_FOLDER/ms_<region>.npz: lat, lon (1e-7 degrees, int32), start (offsets per line), width_m
Needs: pip install duckdb"""
import struct
import sys
from pathlib import Path

import numpy as np

URL = "https://data.source.coop/nlebovits/microsoft-ml-road-detections/road-detections/by_country/country=IND/IND.parquet"
from export_roads import REGIONS


def lines_from_wkb(blob):
    """Points of a WKB LineString or MultiLineString as a list of (lon, lat) arrays."""
    b = bytes(blob)

    def one(off):
        order = "<" if b[off] == 1 else ">"
        kind = struct.unpack_from(order + "I", b, off + 1)[0] % 1000
        if kind == 2:
            n = struct.unpack_from(order + "I", b, off + 5)[0]
            xy = np.frombuffer(b, dtype=order + "f8", count=2 * n, offset=off + 9).reshape(n, 2)
            return [xy], off + 9 + 16 * n
        if kind == 5:
            n = struct.unpack_from(order + "I", b, off + 5)[0]
            out, at = [], off + 9
            for _ in range(n):
                part, at = one(at)
                out += part
            return out, at
        raise ValueError(f"unexpected geometry type {kind}")

    return one(0)[0]


def main(out):
    import duckdb
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{URL}')").fetchall()]
    width = next((c for c in cols if "width" in c.lower()), None)
    Path(out).mkdir(parents=True, exist_ok=True)
    for name in ("haryana", "westup"):
        s, n, w, e = REGIONS[name]
        q = (f"SELECT geometry{', ' + width if width else ''} FROM read_parquet('{URL}') "
             f"WHERE bbox.xmin <= {e} AND bbox.xmax >= {w} AND bbox.ymin <= {n} AND bbox.ymax >= {s}")
        rows = con.execute(q).fetchall()
        lat, lon, start, wid = [], [], [0], []
        for row in rows:
            for xy in lines_from_wkb(row[0]):
                if len(xy) < 2:
                    continue
                lon.append(np.round(xy[:, 0] * 1e7).astype(np.int32))
                lat.append(np.round(xy[:, 1] * 1e7).astype(np.int32))
                start.append(start[-1] + len(xy))
                wid.append(float(row[1]) if width and row[1] is not None else np.nan)
        np.savez_compressed(f"{out}/ms_{name}.npz", lat=np.concatenate(lat), lon=np.concatenate(lon), start=np.array(start, np.int64), width_m=np.array(wid, np.float32))
        print(f"{name}: {len(wid)} detected road lines, {start[-1]} points")


if __name__ == "__main__":
    main(sys.argv[1])
