"""Planned route as a hint at junctions. It works only when navigation is active, so it is reported separately.

Particles at a junction prefer road pieces on the route. If the route check says the car has left the route,
the hint is switched off for the rest of the outage, so a wrong route should do little lasting harm.
"""
import math

import numpy as np
from scipy.spatial import cKDTree

import config  # noqa: F401  sets the import path
import idr_all_in_one_new as legacy

ROUTE_BONUS = 10.0                         # a route piece is this many times likelier at a junction
ROUTE_NEAR_M = 25.0
ROUTE_BEARING_DEG = 60.0


def route_mask(road, route_x, route_y):
    """True for road pieces that lie along the route, in its direction of travel."""
    tree = cKDTree(np.c_[route_x, route_y])
    bearing = np.arctan2(np.gradient(route_x), np.gradient(route_y))
    dist, nearest = tree.query(np.c_[road.seg_x, road.seg_y])
    same_way = np.abs(np.angle(np.exp(1j * (np.asarray(road.seg_bearing) - bearing[nearest])))) < math.radians(ROUTE_BEARING_DEG)
    on, total = np.zeros(road.E), np.zeros(road.E)
    np.add.at(total, road.seg_edge, 1)
    np.add.at(on, road.seg_edge, (dist < ROUTE_NEAR_M) & same_way)
    return on / np.maximum(total, 1) > 0.6


def install():
    """Adds the hint to the map filter. Without a route on the road map, nothing changes."""
    original_step = legacy.MapParticleFilter.step
    original_next = legacy.MapParticleFilter._next_edges

    def next_edges(self):
        mask = getattr(self.road, "route_on", None)
        if mask is None or self.heading is None or getattr(self.road, "route_off", False):
            return original_next(self)
        before_e, before_s, before_w = self.e.copy(), self.s.copy(), self.w.copy()
        original_next(self)
        changed = np.where(self.e != before_e)[0]
        if len(changed) == 0:
            return None
        # a particle that picked a road off the route gets another draw, in proportion to the bonus
        off = changed[~mask[self.e[changed]]]
        retry = off[self.rng.random(len(off)) < 1.0 - 1.0 / ROUTE_BONUS]
        for _ in range(3):
            if len(retry) == 0:
                break
            self.e[retry], self.s[retry], self.w[retry] = before_e[retry], before_s[retry], before_w[retry]
            original_next(self)
            retry = retry[~mask[self.e[retry]]]
        return None

    def step(self, distance, heading):
        estimate = original_step(self, distance, heading)
        monitor = getattr(self.road, "route_monitor", None)
        if monitor is not None and not getattr(self.road, "route_off", False):
            self.road.route_moved += distance
            sigma = legacy.ROUTE_SIGMA_M + legacy.ROUTE_SIGMA_SHARE * self.road.route_moved
            if not monitor.update(estimate[0], estimate[1], sigma):
                self.road.route_off = True
        return estimate

    legacy.MapParticleFilter._next_edges = next_edges
    legacy.MapParticleFilter.step = step


def set_route(road, route_x=None, route_y=None):
    road.route_on = None if route_x is None else route_mask(road, route_x, route_y)
    road.route_monitor = None if route_x is None else legacy.RouteMonitor(route_x, route_y)
    road.route_off, road.route_moved = False, 0.0
