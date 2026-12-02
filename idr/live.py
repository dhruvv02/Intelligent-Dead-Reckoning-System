"""The system one sample at a time, the way a phone delivers them. It runs the same engine as the batch tests, in idr/run.py, so the two cannot drift apart.

    stream = IDRStream("out/trees_final.pkl", "maps/here.graphml")
    out = stream.push(acc, gyro, mag, fix=(lat, lon, speed, course_deg, accuracy) or None, vib=100 Hz vertical samples since the last row)

While GPS arrives the status is GNSS. When no fix has come for a while, it goes back to the last good fix, dead-reckons up to now and carries on: DR, or DR+MAP on a road. When GPS returns,
the corrected path through the outage comes back once in out.track. Memory grows by roughly 10 MB an hour of drive.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .adapt import OwnCar, Practice
from .features import LiveFeatures
from .models import load_models
from .planner import SpeedStack
from .roads import RoadGraph
from .run import DriveRun, Outage
from .settings import ANCHOR_LOOK_BACK_S, FULL, HZ, MAP, METHODS, N_ROAD_FEATURES, FilterSettings
from .track import Track
from .wheel import LiveTyreTracker

LOSS_MIN_S, LOSS_MAX_S, LOSS_GAPS = 3.0, 15.0, 2.5      # GPS counts as lost after this many typical gaps between fixes, within these limits
ROAD_SEARCH_M = 30.0


@dataclass
class Output:
    status: str                                # WAIT, GNSS, DR or DR+MAP
    latitude: float = float("nan")
    longitude: float = float("nan")
    heading_deg: float = float("nan")
    speed_ms: float = float("nan")
    seconds_lost: float = 0.0
    error_m: float | None = None               # against real GPS, only when GPS is hidden on purpose and still arriving
    track: list | None = field(default=None, repr=False)     # (row, lat, lon) through the outage, once, when GPS returns


class IDRStream:
    def __init__(self, model_path, map_path=None, practice=True, tyre=True, own=False, outage_settings=None, sensor_dtype=np.float32, gps_dtype=np.float32):
        self.base = load_models(model_path)
        self.map_path = Path(map_path) if map_path else None
        tracker = LiveTyreTracker() if tyre else None
        self.stack = SpeedStack(self.base, Practice(self.base, None) if practice else None, OwnCar(None) if own else None, tracker)
        self.t = Track(dtype=sensor_dtype)
        if gps_dtype != sensor_dtype:
            self.t.gps_speed, self.t.gps_course, self.t.gps_accuracy = (a.astype(gps_dtype) for a in (self.t.gps_speed, self.t.gps_course, self.t.gps_accuracy))
        self.features = LiveFeatures()
        self.run = DriveRun(self.t, self.stack, FilterSettings(), live=True)
        self.settings = outage_settings or METHODS[MAP if self.map_path else FULL]
        self.practice = practice
        self.road_rows = np.full((7200, N_ROAD_FEATURES), np.nan, np.float32)
        self.high_rows = None
        self.outage, self.hidden, self.last_fix = None, False, None
        self.real_fix = None
        self.start_override, self.seed_override = None, None   # tests set these to reproduce a stored outage

    def hide_gps(self, hidden=True):
        """Tests the system live: fixes keep arriving but the engine does not see them, so the estimate can be compared with them."""
        self.hidden = hidden

    def _load_road(self):
        if self.map_path is not None and self.run.road is None and self.t.frame is not None and not getattr(self, "_road_tried", False):
            self._road_tried = True
            self.run.road = RoadGraph.load(self.map_path, self.t.frame)

    def _practice_road(self, j, i, heading_rad):
        """Road features under the GPS track, for practice outages."""
        road, rows = self.run.road, self.road_rows
        if j >= len(rows):
            rows = self.road_rows = np.vstack([rows, np.full_like(rows, np.nan)])
        if j:
            rows[j] = rows[j - 1]
        if road is not None and np.isfinite(self.t.gps_x[i]):
            near = road.start_candidates(self.t.gps_x[i], self.t.gps_y[i], heading_rad, radius=ROAD_SEARCH_M)
            if near:
                e, s, _ = min(near, key=lambda c: c[2])
                value = road.features(int(e), s)
                known = np.isfinite(value)                 # each feature holds its last known value across gaps, such as a road with no posted limit
                rows[j, known] = value[known]
        self.run._road_series = rows[:j + 1]

    def _loss_after_s(self):
        fixes = self.t.fixes[-20:]
        if len(fixes) < 3:
            return LOSS_MIN_S
        return float(np.clip(LOSS_GAPS * np.median(np.diff(fixes)) / HZ, LOSS_MIN_S, LOSS_MAX_S))

    def push(self, acc, gyro, mag=(np.nan, np.nan, np.nan), fix=None, vib=None, high=None, road_heading=None):
        """One 10 Hz row. Returns an Output."""
        t, run = self.t, self.run
        real = fix
        if self.hidden:
            fix = None
        returning = fix is not None and self.outage is not None
        i = t.append(acc, gyro, mag, fix)
        if t.is_fix[i]:
            self.last_fix = i
        tracker = self.stack.tracker
        if tracker is not None and vib is not None:
            tracker.add_samples(vib)
        row = self.features.push(acc, gyro)
        self._load_road()
        if row is not None:
            j = i // HZ
            run.add_second(row, self.features.bump_in_second(), t.gps_speed[i], high)
            if tracker is not None:
                tracker.add_second(j, t.gps_speed[i])
            if high is not None:
                self._add_high(j, high)
            if self.practice:
                self._practice_road(j, i, np.radians(t.gps_course[i]) if road_heading is None else road_heading)
        if returning:
            track = self._end_outage(i)
        else:
            track = None
            run.gps_on_step(i, save=bool(t.is_fix[i]))
            if t.is_fix[i]:
                self._forget_old(i)
        return self._report(i, real, track)

    def _add_high(self, j, high):
        if self.high_rows is None:
            self.high_rows = np.full((7200, len(high)), np.nan, np.float32 if np.asarray(high).dtype == np.float32 else float)
        if j >= len(self.high_rows):
            self.high_rows = np.vstack([self.high_rows, np.full_like(self.high_rows, np.nan)])
        self.high_rows[j] = high
        self.run._high = self.high_rows[:j + 1]

    def _forget_old(self, i):
        oldest = i - (ANCHOR_LOOK_BACK_S + 2 * int(LOSS_MAX_S)) * HZ
        for k in [k for k in self.run.saved if k < oldest]:
            del self.run.saved[k], self.run.healthy[k]

    def _end_outage(self, i):
        """GPS is back: gives the corrected path and starts the normal filter from the best estimate, so the first fix cannot be rejected."""
        t, run, o = self.t, self.run, self.outage
        x, y = o.advance(i)
        rows = [r[0] for r in o.trail]
        xs, ys = np.array(self.outage_xs + [x]), np.array(self.outage_ys + [y])
        rx, ry = o.rts_track(rows[0], len(xs), i)
        cx, cy = np.where(np.isnan(rx), xs, (xs + rx) / 2), np.where(np.isnan(ry), ys, (ys + ry) / 2)     # road track and smoothed track together limit the bad cases
        lat, lon = t.frame.to_lat_lon(cx, cy)
        track = list(zip(rows, lat.tolist(), lon.tolist()))
        f = run.gps_returns(o.f, x, y, (i - o.f0) / HZ)
        f.cfg = run.cfg
        run.recalibrate_if_due(i)
        run.f = f
        run.saved[i] = (f.copy(), run.gyro_cal, run.compass_cal)
        run.healthy[i] = run.sensors_ok(i) and not run.g_useless
        run.gps_update(f, i)
        self.outage = None
        return track

    def _report(self, i, real, track):
        t, run = self.t, self.run
        if not run.started or self.last_fix is None or i < self.last_fix:
            return Output("WAIT", seconds_lost=0.0)
        age = (i - self.last_fix) / HZ
        if self.outage is None and age > self._loss_after_s() and self.last_fix in run.saved:
            start = self.last_fix if self.start_override is None else self.start_override
            self.outage = Outage(run, start, self.settings, self.last_fix if self.seed_override is None else self.seed_override)
            self.outage_xs, self.outage_ys = [], []
            for r in range(self.outage.first, i):
                x, y = self.outage.advance(r)
                self.outage_xs.append(x)
                self.outage_ys.append(y)
        if self.outage is None:
            s = run.f.s
            lat, lon = t.frame.to_lat_lon(s[0], s[1])
            return Output("GNSS", float(lat), float(lon), float(np.degrees(s[2]) % 360), float(s[3]), age, None, track)
        x, y = self.outage.advance(i)
        self.outage_xs.append(x)
        self.outage_ys.append(y)
        s = self.outage.f.s
        lat, lon = t.frame.to_lat_lon(x, y)
        error = None
        if real is not None:
            rx, ry = t.frame.to_xy(real[0], real[1])
            error = float(np.hypot(rx - x, ry - y))
        return Output("DR+MAP" if self.outage.on_map else "DR", float(lat), float(lon), float(np.degrees(s[2]) % 360), float(s[3]), age, error, track)
