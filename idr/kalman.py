"""The Kalman filter. State: x, y, heading, speed. Moving along the heading builds in that a car cannot slide sideways. Losing GPS means skipping the GPS update, so there is no mode switch."""
import math

import numpy as np


def wrap(a):
    """Angle into -pi..pi."""
    return (a + math.pi) % (2 * math.pi) - math.pi


class VehicleFilter:
    def __init__(self, settings):
        self.cfg = settings
        self.s = np.zeros(4)
        self.P = np.diag([1e4, 1e4, 10.0, 100.0])
        self.compass_rejected = 0
        self.road_doubt = 0                                # seconds the gyro heading and the likely road have disagreed

    def copy(self):
        c = VehicleFilter(self.cfg)
        c.s, c.P = self.s.copy(), self.P.copy()
        c.compass_rejected = self.compass_rejected
        return c

    def predict(self, turn_rate, dt):
        x, y, psi, v = self.s
        s, c = math.sin(psi), math.cos(psi)
        self.s = np.array([x + v * s * dt, y + v * c * dt, wrap(psi + turn_rate * dt), max(v, 0.0)])
        F = np.eye(4)
        F[0, 2], F[0, 3] = v * c * dt, s * dt
        F[1, 2], F[1, 3] = -v * s * dt, c * dt
        q_turn = (self.cfg.turn_sigma + self.cfg.turn_scale_sigma * abs(turn_rate)) * dt
        self.P = F @ self.P @ F.T + np.diag([0.01, 0.01, q_turn ** 2, self.cfg.accel_sigma ** 2 * dt])
        self.last_predict = (self.s.copy(), self.P.copy(), F)      # the track smoother needs these

    def _update(self, z, idx, var, angle=False, gate=None):
        """Measures state entries `idx` with variances `var`. Returns False if the gate rejects it."""
        idx = list(idx)
        H = np.zeros((len(idx), 4))
        H[range(len(idx)), idx] = 1
        innov = np.asarray(z, float) - self.s[idx]
        if angle:
            innov = np.array([wrap(a) for a in innov])
        S = H @ self.P @ H.T + np.diag(var)
        if gate is not None and float(innov @ np.linalg.solve(S, innov)) > gate:
            return False
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ innov
        self.s[2] = wrap(self.s[2])
        self.P = (np.eye(4) - K @ H) @ self.P
        return True

    def update_gps(self, x, y, accuracy, speed, course):
        first = self.P[0, 0] > 1e3
        r = max(accuracy, 3.0) ** 2
        if not self._update([x, y], [0, 1], [r, r], gate=None if first else self.cfg.gps_gate):
            self._update([x, y], [0, 1], [25 * r, 25 * r])         # maybe we are the ones lost: accept, weakly
        self._update([speed], [3], [self.cfg.gps_speed_sigma ** 2])
        if speed > 4:
            if first or self.P[2, 2] > 1:
                self.s[2] = course
            self._update([course], [2], [math.radians(self.cfg.gps_course_sigma_deg) ** 2], angle=True)

    def update_compass(self, heading, sigma):
        sigma = max(sigma, math.radians(self.cfg.compass_min_sigma_deg))
        if self._update([heading], [2], [sigma ** 2], angle=True, gate=self.cfg.compass_gate):
            self.compass_rejected = 0
            return True
        self.compass_rejected += 1
        if self.cfg.compass_lost_after and self.compass_rejected >= self.cfg.compass_lost_after:
            self.P[2, 2] = max(self.P[2, 2], wrap(heading - self.s[2]) ** 2)     # it keeps disagreeing, so the gyro has probably drifted
            self._update([heading], [2], [sigma ** 2], angle=True)
            self.compass_rejected = 0
        return False

    def update_ai(self, speed, sigma, p_stop, bump):
        cfg = self.cfg
        if cfg.use_stop_detector and p_stop > cfg.stop_probability:
            target = max(self.s[3] - cfg.stop_max_braking, 0.0) if cfg.stop_max_braking else 0.0     # speed falls only as fast as a car brakes
            self._update([target], [3], [0.2 ** 2])
            return
        if not cfg.use_ai_speed:
            return
        sigma = sigma if cfg.use_ai_sigma else cfg.fixed_ai_sigma
        if bump:
            sigma *= cfg.bump_distrust
        self._update([speed], [3], [sigma ** 2])
