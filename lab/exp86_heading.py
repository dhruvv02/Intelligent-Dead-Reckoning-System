"""exp86: heading from the GPS track at low speed.

Both engines ignore the phone's GPS course below 4 m/s (14 km/h), so during a slow crawl through a village the heading runs on the gyro alone,
and a loss that begins in such a crawl starts with a stale heading: on 8 Nov a 121 s loss from 6 km/h ended 371 m off, pointing the wrong way
(lab/EXPERIMENT_LOG.md, 8-9 Nov rides). The GPS positions still trace the direction of travel: the bearing from a fix a few metres back to the
current fix is a heading measurement that does not depend on the phone's course filter.
  track:   when speed <= 4 m/s and the car has moved at least MIN_DISP m since a fix within BACK_S s, update the heading with that bearing,
           sigma = atan(2 x accuracy / displacement), clipped to [SIG_LO, SIG_HI] degrees
  course:  as track, plus the GPS course itself between LOW_V and 4 m/s with sigma COURSE_SIG degrees
Past fixes only. install(mode) wraps DriveRun._gps_update."""
import math
import os

import numpy as np

import idr_all_in_one_new as legacy

MIN_DISP, BACK_S, SIG_LO, SIG_HI = float(os.environ.get("EXP_HEAD_DISP", 6.0)), 15, 8.0, 35.0
LOW_V, COURSE_SIG = 1.5, 15.0


def install(mode="track"):
    if hasattr(legacy.DriveRun, "_h86_plain"):
        return
    legacy.DriveRun._h86_plain = legacy.DriveRun._gps_update

    def _gps_update(self, f, i):
        legacy.DriveRun._h86_plain(self, f, i)
        d = self.d
        speed = float(d["gps_speed"].values[i])
        if speed > 4 or speed < LOW_V or f.P[0, 0] > 1e3:
            return
        acc = float(d["gps_accuracy"].values[i])
        if not np.isfinite(acc) or acc > 30:
            return
        fixes = self.fixes[(self.fixes < i) & (self.fixes >= i - BACK_S * legacy.HZ)]
        done = False
        for j in fixes[::-1]:
            dx, dy = self.gps_x[i] - self.gps_x[j], self.gps_y[i] - self.gps_y[j]
            disp = math.hypot(dx, dy)
            if disp >= MIN_DISP:
                sigma = math.radians(min(max(math.degrees(math.atan2(2 * max(acc, 3.0), disp)), SIG_LO), SIG_HI))
                f._update([math.atan2(dx, dy)], [2], [sigma ** 2], angle=True)
                done = True
                break
        if mode == "course" and not done:
            f._update([math.radians(float(d["gps_course"].values[i]))], [2], [math.radians(COURSE_SIG) ** 2], angle=True)

    legacy.DriveRun._gps_update = _gps_update
