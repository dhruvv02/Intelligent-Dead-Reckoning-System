"""The speed during an outage, one second at a time: trees, then practice, then the own-car model, then the wheel tracker. Nothing is worked out before its second arrives,
so the same code serves a stored drive and a live one."""
import numpy as np

from .adapt import OWN_WEIGHT
from .settings import ANCHOR_MAX_S

BLOCK_S = 120                              # with a stored drive, trees are evaluated a block at a time: the numbers are the same, only faster


class SpeedStack:
    def __init__(self, base, practice=None, own=None, tracker=None):
        self.base, self.practice, self.own, self.tracker = base, practice, own, tracker
        self.source = None

    def bind(self, source):
        """Source gives F(), gps(), road_series() and high(), each as known so far."""
        self.source = source
        if self.practice is not None:
            self.practice.source = source
            if self.tracker is not None:
                self.practice.tracker_covers = self._tracker_covers
        if self.own is not None:
            self.own.source = source

    def _tracker_covers(self, start):
        gps = self.source.gps()
        return self.tracker.ratio(start) is not None and gps[min(start, len(gps) - 1)] >= self.tracker.GATE

    def plan(self, j0, v0, relative, trust):
        return OutagePlan(self, j0, v0, relative, trust)


class OutagePlan:
    """Speeds for one outage. j0 is the anchor second, v0 the speed at it."""

    def __init__(self, stack, j0, v0, relative, trust):
        self.stack, self.j0, self.v0, self.relative, self.trust = stack, j0, v0, relative, trust
        tracker = stack.tracker
        self.state_a = tracker.start(j0, v0) if tracker is not None else None
        self.state_b = None
        self.next_a = j0 + 1
        self.done = {}
        self.tree = {}

    def _tree(self, t):
        if t not in self.tree:
            F = self.stack.source.F()
            rows = np.arange(t, min(t + BLOCK_S, len(F)))
            speed, _ = self.stack.base.anchored_change(F, self.j0, rows, self.v0, self.relative)
            self.tree.update(zip(rows.tolist(), speed.tolist()))
        return self.tree[t]

    def sigma(self, j):
        return float(self.stack.base.anchored_sigma[min(j - self.j0, ANCHOR_MAX_S)])

    def anchored(self, j):
        """Speed for second j from the anchored trees and everything on top of them. These run in order, because the wheel tracker has a memory."""
        s = self.stack
        while self.next_a <= j:
            t = self.next_a
            value = self._tree(t)
            k = t - self.j0 - 1
            if s.practice is not None and not self.relative:
                c = s.practice.correction(self.j0)
                if c is not None and k < len(c):
                    value = float(np.clip(value + c[k], 0, None))
            if s.own is not None:
                change = s.own.change(self.j0, k)
                if change is not None:
                    value = (1 - OWN_WEIGHT) * value + OWN_WEIGHT * float(np.clip(self.v0 + change, 0, None))
            if s.tracker is not None:
                value = s.tracker.step(self.state_a, t, value)
            self.done[t] = self.v0 + self.trust * (value - self.v0)
            self.next_a += 1
        return self.done[j]

    def road(self, t, road_now, road_start):
        """Speed for second t from the road-aware trees, given the road a second earlier."""
        s = self.stack
        value = s.base.road_speed(s.source.F(), self.j0, t, self.v0, road_now, road_start, self.trust, self.relative)
        k = t - self.j0 - 1
        if s.practice is not None:
            c = s.practice.road_correction(self.j0)
            c = s.practice.correction(self.j0) if c is None else c
            if c is not None and not self.relative and 0 <= k < len(c):
                value = max(value + self.trust * float(c[k]), 0.0)
        if s.own is not None:
            change = s.own.change(self.j0, k)
            if change is not None:
                value = float((1 - OWN_WEIGHT) * value + OWN_WEIGHT * max(self.v0 + self.trust * change, 0.0))
        if s.tracker is not None:
            if self.state_b is None:
                self.state_b = s.tracker.start(self.j0, self.v0)
            value = s.tracker.step(self.state_b, t, value)
        return value

