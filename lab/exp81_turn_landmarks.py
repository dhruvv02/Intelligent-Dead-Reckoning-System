"""exp81: junction turns as fixed points in the map filter (the owner's fixed-point idea, turns only; no speed breakers).
exp80 showed turns do not fully reset the along-road error: 60 s outages whose last big turn came in their final third still end 22 m off
(median), close to outages with no turn. The filter scores each guess every second by its road direction against the measured heading with one
tolerance (15 degrees) and a weight floor of 1e-3, on straight roads and in turns alike. A turn is a much sharper landmark: a guess that reaches
the junction a few seconds early or late shows a 60-90 degree mismatch for those seconds. Here, only while the measured heading is turning faster
than TURN_RATE degrees per second, the tolerance is TURN_SIGMA degrees and the floor TURN_FLOOR, so mistimed guesses are removed and the
survivors sit at the junction: the along-road error resets there. On straight roads nothing changes (exp: a tighter tolerance everywhere gave
no gain). install() patches idr_all_in_one_new.MapParticleFilter.step."""
import math
import os

import numpy as np

import idr_all_in_one_new as I

TURN_RATE = float(os.environ.get("EXP_TURN_RATE", 8.0))          # degrees per second of measured heading change
TURN_SIGMA = float(os.environ.get("EXP_TURN_SIGMA", 7.0))        # degrees
TURN_FLOOR = float(os.environ.get("EXP_TURN_FLOOR", 1e-5))


def install():
    if hasattr(I.MapParticleFilter, "_turn_plain_step"):
        return
    I.MapParticleFilter._turn_plain_step = I.MapParticleFilter.step

    def step(self, distance, heading):
        prev = getattr(self, "_turn_prev_heading", None)
        self._turn_prev_heading = heading
        turning = prev is not None and heading is not None and abs(math.degrees(math.atan2(math.sin(heading - prev), math.cos(heading - prev)))) > TURN_RATE
        if not turning or not self.use_heading or distance <= 0.5:
            return I.MapParticleFilter._turn_plain_step(self, distance, heading)
        # one sharper heading score for this second, before the usual step (which applies its own, normal score)
        x, y, b = self.road.locate(self.e, self.s + self.k * distance)
        sharp = np.exp(-0.5 * (np.angle(np.exp(1j * (heading + self.dh - b))) / math.radians(TURN_SIGMA)) ** 2) + TURN_FLOOR
        w = self.w * sharp
        tot = w.sum()
        if np.isfinite(tot) and tot > 0:
            self.w = w / tot
        return I.MapParticleFilter._turn_plain_step(self, distance, heading)

    I.MapParticleFilter.step = step
