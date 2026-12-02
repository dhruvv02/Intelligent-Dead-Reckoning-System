"""Gyro and compass calibration, gravity axis, choice of anchor, stop self-check and the check on the last fix, on data with a known answer."""
import math
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

import config  # noqa: F401, E402
import engine_v11 as E  # noqa: E402
import idr_all_in_one_new as I  # noqa: E402


def turns(n=60, k=(0.0, 0.0, -1.0), bias=0.01, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    gyro_sum = rng.normal(0, 0.4, (n, 3))
    dt = np.full(n, 5.0)
    return gyro_sum, gyro_sum @ np.array(k) + bias * dt + rng.normal(0, noise, n) if noise else gyro_sum @ np.array(k) + bias * dt, dt


def test_gyro_fit_finds_the_axis_sign_and_bias():
    g = I.GyroCalibration().fit(*turns())
    assert g.ok and g.k == pytest.approx([0, 0, -1], abs=0.02) and g.bias == pytest.approx(0.01, abs=0.005)


def test_gyro_fit_finds_a_tilted_axis():
    k = np.array([0.6, 0.0, 0.8])
    g = I.GyroCalibration().fit(*turns(k=k, bias=0.0))
    assert g.k == pytest.approx(k, abs=0.02)


def test_gyro_with_too_few_pairs_stays_on_its_prior():
    g = I.GyroCalibration(prior=[0, 1, 0]).fit(*turns(n=8))
    assert not g.ok and g.k == pytest.approx([0, 1, 0])


def test_gyro_on_a_straight_road_learns_nothing():
    gyro_sum, _, dt = turns()
    g = I.GyroCalibration().fit(gyro_sum, np.zeros(len(dt)), dt)
    assert not g.ok


def test_gyro_unrelated_to_real_turning_is_called_useless():
    rng = np.random.default_rng(3)
    gyro_sum, _, dt = turns(n=80)
    g = I.GyroCalibration().fit(gyro_sum, rng.normal(0, 0.5, 80), dt)
    assert g.useless and not g.ok


def test_a_clearly_good_plain_fit_becomes_the_phones_own():
    g = I.GyroCalibration(prior=[1, 0, 0]).fit(*turns(n=60, noise=0.005))
    assert g.own == pytest.approx([0, 0, -1], abs=0.02) and g.k == pytest.approx([0, 0, -1], abs=0.02)


def test_turn_rate_is_k_dot_gyro_plus_bias():
    g = I.GyroCalibration()
    g.k, g.bias = np.array([1.0, 2.0, 3.0]), 0.5
    assert g.turn_rate(np.array([1.0, 1.0, 1.0])) == 6.5


def compass_data(n=50, seed=0):
    course = np.random.default_rng(seed).uniform(-math.pi, math.pi, n)
    return np.c_[30 * np.cos(course) + 5, 30 * np.sin(course) - 3, np.full(n, -20.0)], course


def test_compass_learns_a_distorted_field_and_reads_heading():
    mag, course = compass_data()
    c = I.CompassCalibration().fit(mag, course)
    assert c.ok and c.heading(np.array([30 * math.cos(1.0) + 5, 30 * math.sin(1.0) - 3, -20.0])) == pytest.approx(1.0, abs=1e-6)


def test_compass_needs_enough_fixes():
    mag, course = compass_data(n=10)
    assert not I.CompassCalibration().fit(mag, course).ok


def test_compass_with_a_meaningless_field_is_not_trusted():
    mag, course = compass_data()
    assert not I.CompassCalibration().fit(np.random.default_rng(1).normal(0, 30, mag.shape), course).ok


def test_compass_notices_steel_from_the_field_strength():
    c = I.CompassCalibration()
    c.field = 40.0
    assert c.is_disturbed(np.array([60.0, 0, 0]), 0.3) and not c.is_disturbed(np.array([40.0, 0, 0]), 0.3)


def test_gravity_accepted_when_it_tracks_gps_turns_even_with_a_bias():
    yaw = np.sin(np.arange(40) / 3.0) * 0.2
    assert E.gravity_follows_gps(yaw + 0.05, yaw)


def test_gravity_refused_at_the_wrong_scale():
    yaw = np.sin(np.arange(40) / 3.0) * 0.2                # GPS turned half what the gyro says: slope 0.5 is below 0.6
    assert not E.gravity_follows_gps(yaw * 0.5, yaw)


def test_gravity_refused_when_unrelated_or_flat():
    rng = np.random.default_rng(0)
    assert not E.gravity_follows_gps(rng.normal(0, 0.2, 40), rng.normal(0, 0.2, 40))
    assert not E.gravity_follows_gps(np.ones(40), np.ones(40))


def test_gyro_bias_needs_enough_pairs_and_a_clear_signal():
    rng = np.random.default_rng(0)
    assert E.gyro_bias_from_gps(np.full(10, 0.03)) == 0.0
    assert E.gyro_bias_from_gps(0.03 + rng.normal(0, 0.002, 60)) == pytest.approx(0.03, abs=0.001)
    assert E.gyro_bias_from_gps(rng.normal(0, 0.05, 60)) == 0.0


@pytest.fixture
def fixes_and_accuracy():
    fixes = np.array([0, 100, 200, 300])
    return fixes, np.full(1000, 5.0)


def test_anchor_is_the_latest_fix_when_it_looks_fine(fixes_and_accuracy):
    fixes, acc = fixes_and_accuracy
    assert E.good_anchor(fixes, acc, 350) == 300
    acc[300] = 45.0                                        # between the good and bad limits: still kept
    assert E.good_anchor(fixes, acc, 350) == 300


def test_anchor_goes_back_past_a_guessing_fix(fixes_and_accuracy):
    fixes, acc = fixes_and_accuracy
    acc[300] = 80.0
    assert E.good_anchor(fixes, acc, 350) == 200


def test_anchor_stays_latest_when_no_recent_fix_is_good(fixes_and_accuracy):
    fixes, acc = fixes_and_accuracy
    acc[[0, 100, 200, 300]] = 80.0
    assert E.good_anchor(fixes, acc, 350) == 300


def test_anchor_ignores_a_good_fix_older_than_two_minutes():
    fixes = np.array([0, 2000])
    acc = np.full(3000, 5.0)
    acc[2000] = 80.0                                       # the good fix at row 0 is 205 s back
    assert E.good_anchor(fixes, acc, 2050) == 2000


def test_anchor_with_no_fix_yet_is_the_row_itself():
    assert E.good_anchor(np.array([500]), np.full(600, 5.0), 100) == 100


def stop_run(p_stop_when_moving, seconds=100):
    n = seconds * I.HZ
    p = np.full(seconds, p_stop_when_moving)
    return types.SimpleNamespace(fixes=np.arange(0, n, I.HZ), ai={"p_stop": p}, d=pd.DataFrame({"gps_speed": np.full(n, 10.0)}))


def test_stop_detector_kept_when_it_rarely_cries_stop():
    assert E.stop_detector_ok(stop_run(0.1), 90 * I.HZ, 0.7)


def test_stop_detector_dropped_when_it_says_stopped_while_gps_moves():
    assert not E.stop_detector_ok(stop_run(0.9), 90 * I.HZ, 0.7)


def test_stop_detector_kept_with_too_little_moving_history():
    assert E.stop_detector_ok(stop_run(0.9), 30 * I.HZ, 0.7)


def fix_run(positions, speed=10.0, course_deg=90.0, gap_s=1.0):
    """Fixes every gap_s along x at the given speed, with their positions as given."""
    fixes = np.arange(len(positions)) * int(gap_s * I.HZ)
    n = int(fixes[-1]) + 1
    gx, gy = np.zeros(n), np.zeros(n)
    gx[fixes] = positions
    d = pd.DataFrame({"gps_speed": np.full(n, speed), "gps_course": np.full(n, course_deg)})
    run = types.SimpleNamespace(d=d, fixes=fixes, gps_x=gx, gps_y=gy)
    run.predict_fix = types.MethodType(I.DriveRun.predict_fix, run)
    run.fix_agrees = types.MethodType(I.DriveRun.fix_agrees, run)
    return run, int(fixes[-1])


def test_trusted_fix_keeps_a_consistent_fix():
    run, last = fix_run([0.0, 10.0, 20.0, 30.0])
    assert I.DriveRun.trusted_fix(run, last) == (30.0, 0.0)


def test_trusted_fix_replaces_a_bounced_fix_with_the_prediction():
    run, last = fix_run([0.0, 10.0, 20.0, 230.0])
    x, y = I.DriveRun.trusted_fix(run, last)
    assert x == pytest.approx(30.0) and y == pytest.approx(0.0, abs=1e-9)


def test_trusted_fix_with_little_history_takes_the_fix():
    run, last = fix_run([0.0, 200.0])
    assert I.DriveRun.trusted_fix(run, last) == (200.0, 0.0)


def test_trusted_fix_slack_lets_a_200m_jump_through_on_sparse_fast_gps():
    """Known limit: the check passes if any recent fix agrees. Three fixes back at 30 m/s and 9 s apart allows 60 + 0.25 x 810 = 262 m."""
    run, last = fix_run([0.0, 270.0, 540.0, 1010.0], speed=30.0, gap_s=9.0)
    assert I.DriveRun.trusted_fix(run, last) == (1010.0, 0.0)


def test_gps_fix_rows_sees_new_fixes_and_skips_empty_ones():
    d = pd.DataFrame({"gps_lat": [0.0, 31.0, 31.0, 31.1, 31.1, 31.1], "gps_lon": [0.0, 75.0, 75.0, 75.0, 75.0, 75.0], "gps_speed": [0.0, 1.0, 1.0, 1.0, 2.0, 2.0], "gps_course": [0.0] * 6})
    assert I.gps_fix_rows(d).tolist() == [1, 3, 4]


def calibration_drive(yaw_rate, acc_up=(0.0, 0.0, 9.8)):
    """A drive whose GPS course follows the yaw rate. The phone's z axis points up, so the gyro reads turning about -z in the engine's clockwise sense."""
    n = len(yaw_rate)
    course = np.cumsum(yaw_rate) / I.HZ
    gyro = np.c_[np.zeros(n), np.zeros(n), -yaw_rate]
    fixes = np.arange(0, n, 30)
    d = pd.DataFrame({"gps_speed": np.full(n, 12.0), "gps_course": np.degrees(course) % 360, "ax": acc_up[0], "ay": acc_up[1], "az": acc_up[2], "gx": gyro[:, 0], "gy": gyro[:, 1], "gz": gyro[:, 2]})
    cum = np.vstack([np.zeros(3), np.cumsum(gyro, axis=0)])[:-1]
    mag = np.full((n, 3), np.nan)
    return d, fixes, cum, mag


def test_plain_calibration_learns_the_gyro_from_gps_turns():
    t = np.arange(6000) / I.HZ
    d, fixes, cum, mag = calibration_drive(0.25 * np.sin(t / 8.0))
    gyro, compass = I.calibrate(d, fixes, cum, mag, 5900)
    assert gyro.ok and gyro.k[2] == pytest.approx(-1.0, abs=0.1) and not compass.ok


def test_calibration_uses_only_the_past():
    t = np.arange(6000) / I.HZ
    d, fixes, cum, mag = calibration_drive(0.25 * np.sin(t / 8.0))
    first, _ = I.calibrate(d, fixes, cum, mag, 3000)
    later = d.copy()
    later.loc[3000:, "gps_course"] = 0.0
    second, _ = I.calibrate(later, fixes, cum, mag, 3000)
    assert first.k == pytest.approx(second.k)


@pytest.fixture
def gravity_calibrate():
    """engine_v11 adds the gravity axis by replacing the calibration function, so it is put back afterwards."""
    plain = I.calibrate
    E.install_gravity_yaw()
    yield I.calibrate
    I.calibrate = plain
    del I._v10_calibrate


def test_gravity_gives_the_axis_on_a_nearly_straight_road(gravity_calibrate):
    t = np.arange(3000) / I.HZ                             # too little turning for a plain fit, and the phone prior is wrong
    d, fixes, cum, mag = calibration_drive(0.004 * np.sin(t / 3.0))
    gyro, _ = gravity_calibrate(d, fixes, cum, mag, 2900, gyro_prior=np.array([1.0, 0.0, 0.0]))
    assert gyro.ok and gyro.k.tolist() == [0.0, 0.0, -1.0]        # exactly gravity, not a fit


def test_gravity_refused_when_the_accelerometer_is_not_steady(gravity_calibrate):
    t = np.arange(3000) / I.HZ
    d, fixes, cum, mag = calibration_drive(0.004 * np.sin(t / 3.0), acc_up=(0.0, 0.0, 15.0))
    gyro, _ = gravity_calibrate(d, fixes, cum, mag, 2900, gyro_prior=np.array([1.0, 0.0, 0.0]))
    assert not gyro.ok
