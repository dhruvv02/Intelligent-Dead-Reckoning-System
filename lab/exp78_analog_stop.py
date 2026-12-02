"""exp78: analog stop detection, an extension of v17's gated analog matching.

Why: on the 7 Nov Xiaomi ride (34 of 71 minutes stopped, phone on a car dashboard) the general stop detector caught only 59 % of stopped seconds,
and in the missed ones the speed model "drove" at about 14 km/h: losses at long stops ended 90-260 m off. A stop detector learned from this
drive's own GPS caught 94 % with 0.1 % false alarms; the analog weights themselves caught 95 % with none (lab/real/stop_diag.py).

How: the same memory and weights as the analog speed (moments every 5 s of the last 900 s of this drive's GPS, features standardised on the
recent past, W = exp(-(Dn - min Dn) / 0.05)). The stop probability of an outage second is the weight on memory moments whose GPS speed was
under 0.5 m/s. It feeds the filter's stop detector (zero-speed update above 0.7):
  max:      the higher of the general detector and the analog one (catches missed stops, keeps the general detector's own catches)
  override: the analog one alone whenever the memory holds at least MIN_STOPPED stopped moments; otherwise the general detector
Past data and the phone's own GPS only. install(mode) wraps DriveRun.tunnel (after engine_v11's installs)."""
import numpy as np

import idr_all_in_one_new as legacy

HISTORY, STEP, MIN_ANALOGS, SD_WINDOW, TAU, STILL, MIN_STOPPED = 900, 5, 20, 1800, 0.05, 0.5, 3


def analog_stop(F, gps, j0, n):
    """Stop probability for seconds j0+1 .. j0+n, or None without enough memory; zeros when the memory holds fewer than MIN_STOPPED stops."""
    a = np.arange(j0, j0 - HISTORY - 1, -STEP)
    a = a[(a >= 0) & (a < len(gps))]
    a = a[np.isfinite(gps[a])]
    n = min(n, len(F) - 1 - j0)
    if len(a) < MIN_ANALOGS or n <= 0:
        return None, 0
    stopped = gps[a] < STILL
    if stopped.sum() < MIN_STOPPED:
        return np.zeros(n), int(stopped.sum())
    t = j0 + 1 + np.arange(n)
    sd = np.nanstd(F[max(j0 - SD_WINDOW, 0):j0 + 1], 0) + 1e-6
    Ft, Fa = np.nan_to_num(F[t] / sd), np.nan_to_num(F[a] / sd)
    D = ((Ft[None, :, :] - Fa[:, None, :]) ** 2).mean(2)
    Dn = D / (np.median(D, axis=0, keepdims=True) + 1e-9)
    W = np.exp(-(Dn - Dn.min(0, keepdims=True)) / TAU)
    W /= W.sum(0, keepdims=True)
    return (W * stopped[:, None]).sum(0), int(stopped.sum())


def install(mode="max"):
    if hasattr(legacy.DriveRun, "_astop_plain"):
        return
    legacy.DriveRun._astop_plain = legacy.DriveRun.tunnel

    def tunnel(self, start, n_rows, settings=None):
        plain = legacy.DriveRun._astop_plain
        models, F = self.models, self.ai.get("F")
        gps = getattr(models, "gps", None)
        if gps is None or F is None or getattr(models, "own_car_active", False):
            return plain(self, start, n_rows, settings)
        j0 = self.outage_start(start) // legacy.HZ
        n = (start + n_rows - j0 * legacy.HZ) // legacy.HZ + 1
        p_an, n_stopped = analog_stop(F, gps, j0, n)
        if p_an is None:
            return plain(self, start, n_rows, settings)
        before = self.ai["p_stop"]
        p = np.asarray(before, dtype=np.float64).copy()
        seg = slice(j0 + 1, j0 + 1 + len(p_an))
        m = len(p[seg])
        if mode == "override" and n_stopped >= MIN_STOPPED:
            p[seg] = p_an[:m]
        else:
            p[seg] = np.maximum(p[seg], p_an[:m])
        self.ai = {**self.ai, "p_stop": p}
        try:
            return plain(self, start, n_rows, settings)
        finally:
            self.ai = {**self.ai, "p_stop": before}

    legacy.DriveRun.tunnel = tunnel
