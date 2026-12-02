"""exp87: the road map feeds the heading back (map-aided heading).

Today the heading feeds the map filter but the map never corrects the heading: it only gates the compass. On the 8-9 Nov rides five losses began
with the right heading and ended 36-92 degrees off, identically with or without the map and compass: the gyro integration itself drifted
(scale or bias on those phones). While the filter's guesses agree on one road (direction mass over MASS) and the car is moving, the road's
direction is a heading measurement: update the filter heading with it (sigma SIGMA degrees, gate GATE degrees, so a wrong road cannot pull the
heading far), once a second. Past data only. install() wraps DriveRun.step (the per-row step that already receives road_bearing)."""
import math
import os

import idr_all_in_one_new as legacy

MASS, SIGMA, GATE, MIN_SPEED = float(os.environ.get("EXP_ROAD_MASS", 0.7)), float(os.environ.get("EXP_ROAD_SIGMA", 10.0)), 25.0, 3.0


def install():
    if hasattr(legacy.DriveRun, "_h87_plain_step"):
        return
    legacy.DriveRun._h87_plain_step = legacy.DriveRun.step

    def step(self, f, gyro_cal, compass_cal, i, ai_offset=0.0, tunnel_ai=None, in_outage=False, road_bearing=None):
        out = legacy.DriveRun._h87_plain_step(self, f, gyro_cal, compass_cal, i, ai_offset, tunnel_ai, in_outage, road_bearing)
        if in_outage and road_bearing is not None and i % legacy.HZ == 0 and f.s[3] > MIN_SPEED and getattr(legacy.DriveRun, "_h87_last_mass", 0.0) >= MASS:
            gap = math.atan2(math.sin(road_bearing - f.s[2]), math.cos(road_bearing - f.s[2]))
            if abs(gap) < math.radians(GATE):
                f._update([road_bearing], [2], [math.radians(SIGMA) ** 2], angle=True)
        return out

    legacy.DriveRun.step = step
    plain_dir = legacy.MapParticleFilter.road_direction

    def road_direction(self):
        b, mass = plain_dir(self)
        legacy.DriveRun._h87_last_mass = mass
        return b, mass

    legacy.MapParticleFilter.road_direction = road_direction
