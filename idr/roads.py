"""The road map: OpenStreetMap roads in local metres, and a particle filter that drives guesses along them.

Every guess has its own road, place on it, speed factor and heading error. Each second it is scored by how well its road's direction agrees with the measured heading.
Wrong roads die out at junctions, and bends fix the position along the road too, which speed alone cannot do.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .settings import CLASS_SPEED, HZ, MAP_HEADING_OFFSET_SD, MAP_HEADING_SIGMA_DEG, MAP_PARTICLES, MAP_SPEED_FIT, MAP_SPEED_SCALE_SD, M_PER_DEG, N_ROAD_FEATURES


class LocalFrame:
    """lat/lon to metres east and north of an origin."""

    def __init__(self, lat0, lon0):
        self.lat0, self.lon0 = lat0, lon0
        self.kx = M_PER_DEG * math.cos(math.radians(lat0))

    def to_xy(self, lat, lon):
        return (np.asarray(lon) - self.lon0) * self.kx, (np.asarray(lat) - self.lat0) * M_PER_DEG

    def to_lat_lon(self, x, y):
        return self.lat0 + np.asarray(y) / M_PER_DEG, self.lon0 + np.asarray(x) / self.kx


def parse_linestring(wkt):
    inner = wkt[wkt.index("(") + 1: wkt.rindex(")")]
    return [tuple(map(float, p.split())) for p in inner.split(",")]



def road_tags(data):
    """(typical speed of this road class, posted limit or NaN), both in m/s, from OpenStreetMap tags."""
    first = lambda text: str(text).strip("[]'").split("'")[0]
    class_speed = CLASS_SPEED.get(first(data.get("highway", "")), 12)
    text = first(data.get("maxspeed", ""))
    try:
        limit = float(text.split()[0]) * (0.447 if "mph" in text else 1 / 3.6)   # OSM: a plain number means km/h
    except (ValueError, IndexError):
        limit = float("nan")
    return class_speed, limit


class RoadGraph:
    """The drive's road network (from idr_output/maps/<drive>.graphml) in the local x/y
    frame. Edges are one-way pieces of road (a two-way street is two edges)."""

    def __init__(self, path, frame):
        import networkx as nx                                    # comes with osmnx
        G = nx.read_graphml(path)
        node_xy = {n: (float(d["x"]), float(d["y"])) for n, d in G.nodes(data=True)}
        edges = list(G.edges(data=True))
        self.E = len(edges)
        tags = [road_tags(data) for _, _, data in edges]
        self.class_speed = np.array([t[0] for t in tags], float)
        self.limit = np.array([t[1] for t in tags], float)
        self.ways_at_end = np.array([float(G.nodes[v].get("street_count", 2)) for _, v, _ in edges])
        base, length, seg_x, seg_y, seg_cum, seg_bearing, seg_edge = [], [], [], [], [], [], []
        offset = 0.0
        for k, (u, v, data) in enumerate(edges):
            pts = parse_linestring(data["geometry"]) if "geometry" in data else [node_xy[u], node_xy[v]]
            lon, lat = np.array(pts).T
            x, y = frame.to_xy(lat, lon)
            cum = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
            base.append(offset)
            length.append(max(cum[-1], 0.1))
            for i in range(len(x) - 1):                          # straight pieces of this edge
                seg_x.append(x[i]); seg_y.append(y[i]); seg_cum.append(offset + cum[i]); seg_edge.append(k)
                seg_bearing.append(math.atan2(x[i + 1] - x[i], y[i + 1] - y[i]))   # 0 = north, clockwise
            offset += max(cum[-1], 0.1) + 1.0                     # all edges laid end to end, 1 m apart
        self.base, self.length = np.array(base), np.array(length)
        self.seg_x, self.seg_y, self.seg_cum = np.array(seg_x), np.array(seg_y), np.array(seg_cum)
        self.seg_bearing, self.seg_edge = np.array(seg_bearing), np.array(seg_edge)
        nid = {n: i for i, n in enumerate(G.nodes)}
        self.u = np.array([nid[e[0]] for e in edges])
        self.v = np.array([nid[e[1]] for e in edges])
        out = [[] for _ in nid]
        for k in range(self.E):
            out[self.u[k]].append(k)
        self.succ = -np.ones((len(nid), max(1, max(len(o) for o in out))), int)   # edges leaving each junction
        self.nsucc = np.array([len(o) for o in out])
        for n, o in enumerate(out):
            self.succ[n, :len(o)] = o
        if len(self.seg_x) == 0:                                  # empty map: RoadGraph.load() discards it
            return
        first = np.r_[True, self.seg_edge[1:] != self.seg_edge[:-1]]
        self.edge_bearing = np.zeros(self.E)
        self.edge_bearing[self.seg_edge[first]] = self.seg_bearing[first]     # direction a road leaves its junction
        self.end_bearing = np.zeros(self.E)
        self.end_bearing[self.seg_edge[np.r_[first[1:], True]]] = self.seg_bearing[np.r_[first[1:], True]]   # and arrives at the next
        # search points every 25 m along each piece, so the middle of a long road is found too
        ends = np.r_[np.diff(self.seg_cum), 0.0]
        last = np.r_[self.seg_edge[1:] != self.seg_edge[:-1], True]        # last piece of each edge
        ends[last] = self.base[self.seg_edge[last]] + self.length[self.seg_edge[last]] - self.seg_cum[last]
        count = np.maximum(np.ceil(ends / 25.0).astype(int), 1)
        self.tree_seg = np.repeat(np.arange(len(self.seg_x)), count)
        frac = np.concatenate([np.arange(c) / c for c in count])
        along = frac * ends[self.tree_seg]
        bearing = self.seg_bearing[self.tree_seg]
        self.tree = cKDTree(np.c_[self.seg_x[self.tree_seg] + along * np.sin(bearing),
                                  self.seg_y[self.tree_seg] + along * np.cos(bearing)])

    @staticmethod
    def load(path, frame):
        if path is None or not Path(path).exists():
            return None
        road = RoadGraph(path, frame)
        return road if road.E > 0 else None

    def locate(self, e, s):
        """(edge, metres along it) -> x, y, road direction."""
        g = self.base[e] + np.clip(s, 0, self.length[e] - 1e-3)
        i = np.searchsorted(self.seg_cum, g, side="right") - 1
        r, b = g - self.seg_cum[i], self.seg_bearing[i]
        return self.seg_x[i] + r * np.sin(b), self.seg_y[i] + r * np.cos(b), b

    def features(self, e, s):
        """what the speed AI may know about a place on the road (edge e, s metres along it)."""
        return np.array([self.class_speed[e], self.limit[e], max(self.length[e] - s, 0.0), self.length[e],
                         self.ways_at_end[e]], dtype=np.float32)

    def start_candidates(self, x, y, heading, radius, max_angle_deg=45.0):
        """Road pieces near (x, y) going roughly in direction `heading`: (edge, metres along, distance)."""
        out = []
        for i in sorted(set(self.tree_seg[self.tree.query_ball_point([x, y], radius + 30)])):
            e, b = self.seg_edge[i], self.seg_bearing[i]
            if abs(math.atan2(math.sin(heading - b), math.cos(heading - b))) > math.radians(max_angle_deg):
                continue
            last = i + 1 >= len(self.seg_edge) or self.seg_edge[i + 1] != e
            piece = (self.base[e] + self.length[e] if last else self.seg_cum[i + 1]) - self.seg_cum[i]
            t = float(np.clip((x - self.seg_x[i]) * math.sin(b) + (y - self.seg_y[i]) * math.cos(b), 0, piece))
            dist = math.hypot(self.seg_x[i] + t * math.sin(b) - x, self.seg_y[i] + t * math.cos(b) - y)
            if dist <= radius:
                out.append((e, self.seg_cum[i] - self.base[e] + t, dist))
        return out



def road_track(path, lat, lon, heading_deg, fill_back=True):
    """Road features per second along a track, held across gaps, NaN if there is no map. The arrays are per sample.
    fill_back gives seconds before a feature was first known its first later value, as the frozen v16 did. That looks ahead, so a live system runs without it."""
    n = len(lat) // HZ + 1
    out = np.full((n, N_ROAD_FEATURES), np.nan, dtype=np.float32)
    known = np.flatnonzero(lat != 0)                       # rows before the first GPS fix hold zeros
    if not len(known):
        return out
    frame = LocalFrame(lat[known[0]], lon[known[0]])
    road = RoadGraph.load(path, frame)
    if road is None:
        return out
    x, y = frame.to_xy(lat[::HZ], lon[::HZ])
    heading = np.radians(heading_deg[::HZ])
    for i in range(len(x)):
        if lat[i * HZ] == 0:
            continue
        near = road.start_candidates(x[i], y[i], heading[i], radius=30.0)
        if near:
            e, s, _ = min(near, key=lambda c: c[2])
            out[i] = road.features(int(e), s)
    held = pd.DataFrame(out).ffill()
    return (held.bfill() if fill_back else held).values.astype(np.float32)


class MapParticleFilter:
    def __init__(self, road, x, y, heading, pos_sd, rng, speed_sd=None, use_heading=True):
        self.road, self.rng, self.n = road, rng, MAP_PARTICLES
        self.use_heading = use_heading                            # False: the heading is unknown, just follow the road
        self.speed_sd = MAP_SPEED_SCALE_SD if speed_sd is None else speed_sd
        self.head_sigma = math.radians(MAP_HEADING_SIGMA_DEG)
        pos_sd = max(pos_sd, 5.0)
        cand = road.start_candidates(x, y, heading, radius=max(30.0, 3 * pos_sd))
        self.ok = len(cand) > 0                                   # no road nearby -> not used
        self.fit = 1.0
        if not self.ok:
            return
        e, s, d = (np.array(c) for c in zip(*cand))
        w = np.exp(-0.5 * (d / pos_sd) ** 2) + 1e-9
        pick = rng.choice(len(cand), size=self.n, p=w / w.sum())
        self.e = e[pick].astype(int)
        self.s = s[pick] + rng.normal(0, 0.7 * pos_sd, self.n)
        self.k = rng.normal(1.0, self.speed_sd, self.n)          # each guess: AI speed x k
        self.dh = rng.normal(0, math.radians(MAP_HEADING_OFFSET_SD), self.n)    # + its own heading error
        self.heading = heading
        self.w = np.full(self.n, 1.0 / self.n)
        self._next_edges()

    def _next_edges(self):
        """Guesses that drove past the end of their road piece continue on a random next piece."""
        road = self.road
        for _ in range(50):
            self.s[self.s < 0] = 0.0
            over = np.where(self.s > road.length[self.e])[0]
            if len(over) == 0:
                break
            self.s[over] -= road.length[self.e[over]]
            node = road.v[self.e[over]]
            cnt = road.nsucc[node]
            pick = (self.rng.random(len(over)) * np.maximum(cnt, 1)).astype(int)
            if self.heading is not None:                              # roads pointing the measured way are likelier
                options = road.succ[node]
                # without a heading, prefer the road that continues straight on
                pointing = (self.heading + self.dh[over][:, None] if self.use_heading else road.end_bearing[self.e[over]][:, None])
                diff = np.angle(np.exp(1j * (pointing - road.edge_bearing[options])))
                p = (np.exp(-0.5 * (diff / math.radians(45.0)) ** 2) + 0.05) * (options >= 0)
                p = np.cumsum(p, axis=1)
                pick = np.minimum((self.rng.random(len(over))[:, None] * p[:, -1:] > p).sum(axis=1), np.maximum(cnt, 1) - 1)
            nxt = road.succ[node, pick]
            back = (road.v[nxt] == road.u[self.e[over]]) & (cnt > 1)   # no U-turn if there is another way
            nxt[back] = road.succ[node[back], (pick[back] + 1) % cnt[back]]
            dead = cnt == 0                                            # dead end: stay, lose weight
            nxt[dead] = self.e[over][dead]
            self.s[over[dead]] = road.length[self.e[over][dead]]
            self.w[over[dead]] *= 1e-3
            self.e[over] = nxt

    def road_direction(self):
        """(direction of the most likely road, share of the weight on it)."""
        top = np.bincount(self.e, weights=self.w, minlength=self.road.E)
        e = int(np.argmax(top))
        on = self.e == e
        _, _, b = self.road.locate(self.e[on], self.s[on])
        return float(np.angle(self.w[on] @ np.exp(1j * b))), float(top[e] / max(self.w.sum(), 1e-12))

    def road_here(self):
        """road features of the most likely road right now."""
        top = np.bincount(self.e, weights=self.w, minlength=self.road.E)
        e = int(np.argmax(top))
        on = self.e == e
        return self.road.features(e, float(self.w[on] @ self.s[on] / max(self.w[on].sum(), 1e-12)))

    def step(self, distance, heading):
        """Drive every guess `distance` m (times its own speed factor), score it against the
        measured heading, return the best estimate (x, y)."""
        self.heading = heading
        self.k += self.rng.normal(0, 0.01, self.n)
        self.s += self.k * distance + self.rng.normal(0, 0.5, self.n)
        self._next_edges()
        x, y, b = self.road.locate(self.e, self.s)
        if MAP_SPEED_FIT and distance > 3.0:                      # a car doing 30 m/s is not on a residential street
            limit = np.where(np.isfinite(self.road.limit[self.e]), self.road.limit[self.e], self.road.class_speed[self.e])
            over = np.maximum(distance - MAP_SPEED_FIT * limit, 0.0)
            self.w = self.w * (np.exp(-0.5 * (over / 3.0) ** 2) + 0.02)
        if distance > 0.5 and self.use_heading:                   # direction means nothing when stopped
            like = np.exp(-0.5 * (np.angle(np.exp(1j * (heading + self.dh - b))) / self.head_sigma) ** 2) + 1e-3
            self.fit = float(self.w @ like)                       # how well the guesses agree with the heading
            self.w *= like
        tot = self.w.sum()
        self.w = self.w / tot if np.isfinite(tot) and tot > 0 else np.full(self.n, 1.0 / self.n)
        top = self.e == np.argmax(np.bincount(self.e, weights=self.w, minlength=self.road.E))
        if self.w[top].sum() > 0.3:                               # the most likely road, not an average of two
            wt = self.w * top
            mx, my = float(wt @ x / wt.sum()), float(wt @ y / wt.sum())
        else:
            mx, my = float(self.w @ x), float(self.w @ y)
        if 1.0 / (self.w ** 2).sum() < self.n / 2:                # resample when few guesses carry the weight
            idx = np.minimum(np.searchsorted(np.cumsum(self.w), (self.rng.random() + np.arange(self.n)) / self.n),
                             self.n - 1)
            self.e, self.s, self.k, self.dh = self.e[idx], self.s[idx], self.k[idx], self.dh[idx]
            self.w = np.full(self.n, 1.0 / self.n)
        return mx, my
