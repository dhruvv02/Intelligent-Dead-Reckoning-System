"""The Kalman filter, angles and the frame. Expected values are worked out by hand from the filter's equations."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

import config  # noqa: F401, E402
import idr_all_in_one_new as I  # noqa: E402


def make(**changes):
    f = I.VehicleFilter(I.FilterSettings(**changes))
    f.P = np.zeros((4, 4))
    return f


@pytest.mark.parametrize("angle, want", [(0.0, 0.0), (math.pi + 0.1, -math.pi + 0.1), (-math.pi - 0.1, math.pi - 0.1), (4 * math.pi + 0.5, 0.5)])
def test_wrap_brings_angles_into_range(angle, want):
    assert I.wrap(angle) == pytest.approx(want)


@pytest.mark.parametrize("heading, dx, dy", [(0.0, 0.0, 1.0), (math.pi / 2, 1.0, 0.0), (math.pi, 0.0, -1.0)])
def test_predict_moves_along_the_heading_clockwise_from_north(heading, dx, dy):
    f = make()
    f.s = np.array([0.0, 0.0, heading, 10.0])
    f.predict(0.0, 0.1)
    assert f.s[0] == pytest.approx(dx, abs=1e-9) and f.s[1] == pytest.approx(dy, abs=1e-9)


def test_predict_turns_and_wraps_past_south():
    f = make()
    f.s = np.array([0.0, 0.0, 3.1, 0.0])
    f.predict(1.0, 0.1)
    assert f.s[2] == pytest.approx(3.2 - 2 * math.pi)


def test_predict_never_leaves_a_negative_speed():
    f = make()
    f.s = np.array([0.0, 0.0, 0.0, -1.0])
    f.predict(0.0, 0.1)
    assert f.s[3] == 0.0


def test_predict_noise_grows_with_turn_rate_and_time():
    f = make()                                             # (0.01 + 0.15 * 0.2) * 0.1 = 0.004 rad, variance 1.6e-5; speed 0.3 ** 2 * 0.1 = 0.009
    f.predict(0.2, 0.1)
    assert f.P[2, 2] == pytest.approx(1.6e-5) and f.P[3, 3] == pytest.approx(0.009)


def test_heading_doubt_becomes_position_doubt_across_the_track():
    f = make()                                             # heading north at 10 m/s for 0.1 s: east error = 1 m per radian, plus 0.01 process noise
    f.s = np.array([0.0, 0.0, 0.0, 10.0])
    f.P[2, 2] = 0.01
    f.predict(0.0, 0.1)
    assert f.P[0, 0] == pytest.approx(0.02) and f.P[1, 1] == pytest.approx(0.01)


def test_equal_trust_lands_half_way_and_halves_the_variance():
    f = make()
    f.s[3], f.P[3, 3] = 10.0, 4.0
    assert f._update([14.0], [3], [4.0])
    assert f.s[3] == pytest.approx(12.0) and f.P[3, 3] == pytest.approx(2.0)


def test_gate_rejects_an_unlikely_measurement_and_changes_nothing():
    f = make()
    f.s[3], f.P[3, 3] = 0.0, 1.0                           # innovation 10, S = 2: 50 is over a gate of 30
    assert not f._update([10.0], [3], [1.0], gate=30.0)
    assert f.s[3] == 0.0 and f.P[3, 3] == 1.0


def test_gate_accepts_a_likely_measurement():
    f = make()
    f.P[3, 3] = 1.0                                        # innovation 5, S = 2: 12.5 is under 30
    assert f._update([5.0], [3], [1.0], gate=30.0)
    assert f.s[3] == pytest.approx(2.5)


def test_heading_update_goes_the_short_way_round():
    f = make()
    f.s[2], f.P[2, 2] = 3.1, 1.0                           # to -3.1 is 0.083 rad forward, not 6.2 back
    f._update([-3.1], [2], [1.0], angle=True)
    assert I.wrap(f.s[2] - (3.1 + (2 * math.pi - 6.2) / 2)) == pytest.approx(0.0, abs=1e-9)


def test_first_gps_fix_is_accepted_however_far():
    f = I.VehicleFilter(I.FilterSettings())
    f.update_gps(5000.0, -3000.0, 5.0, 0.0, 0.0)
    k = 1e4 / (1e4 + 25.0)                                 # starting variance 1e4 against 5 m accuracy, with no gate on the first fix
    assert f.s[0] == pytest.approx(5000.0 * k) and f.s[1] == pytest.approx(-3000.0 * k)


def test_gps_accuracy_has_a_floor_of_three_metres():
    f = make()
    f.P[0, 0] = f.P[1, 1] = 9.0                            # variance 9 against a floor of 3 ** 2: half way, though the phone claims 1 m
    f.update_gps(10.0, 0.0, 1.0, 0.0, 0.0)
    assert f.s[0] == pytest.approx(5.0)


def test_a_far_fix_is_taken_only_weakly():
    f = make()
    f.P[0, 0] = f.P[1, 1] = 25.0                           # r = 25, S = 50: 1000 ** 2 / 50 is rejected, then r becomes 625, so K = 25 / 650
    f.update_gps(1000.0, 0.0, 5.0, 0.0, 0.0)
    assert f.s[0] == pytest.approx(1000.0 * 25.0 / 650.0)


def test_gps_course_counts_only_when_moving():
    f = make()
    f.P[2, 2] = 0.01
    f.update_gps(0.0, 0.0, 5.0, 3.0, 0.1)
    assert f.s[2] == 0.0
    f.update_gps(0.0, 0.0, 5.0, 5.0, 0.1)
    assert 0.0 < f.s[2] < 0.1


def test_a_lost_heading_jumps_straight_to_the_gps_course():
    f = make()
    f.s[2], f.P[2, 2] = 2.0, 2.0
    f.update_gps(0.0, 0.0, 5.0, 10.0, 0.5)
    assert f.s[2] == pytest.approx(0.5)


def test_compass_is_never_trusted_more_than_its_floor():
    f = make()
    f.P[2, 2] = math.radians(8.0) ** 2                     # sigma 0.001 is raised to 8 degrees: half way
    assert f.update_compass(0.1, 0.001)
    assert f.s[2] == pytest.approx(0.05)


def test_compass_that_keeps_disagreeing_wins_on_the_third_try():
    f = make()
    f.P[2, 2] = 1e-4
    assert not f.update_compass(1.5, 0.1) and f.compass_rejected == 1 and f.s[2] == 0.0
    assert not f.update_compass(1.5, 0.1) and f.compass_rejected == 2 and f.s[2] == 0.0
    f.update_compass(1.5, 0.1)
    assert f.compass_rejected == 0 and f.s[2] > 1.4        # variance raised to 1.5 ** 2, far above the compass's 8 degrees


def test_stop_detector_brakes_no_harder_than_a_car_can():
    f = make()
    f.s[3], f.P[3, 3] = 20.0, 0.04                         # target max(20 - 5, 0) = 15 at variance 0.04: half way
    f.update_ai(99.0, 1.0, 0.9, False)
    assert f.s[3] == pytest.approx(17.5)


def test_stop_detector_below_threshold_uses_the_speed_model():
    f = make()
    f.s[3], f.P[3, 3] = 10.0, 1.0
    f.update_ai(14.0, 1.0, 0.5, False)
    assert f.s[3] == pytest.approx(12.0)


def test_a_bump_trusts_the_speed_model_three_times_less():
    f = make()
    f.s[3], f.P[3, 3] = 10.0, 9.0                          # sigma 1 x 3: variance 9, half way
    f.update_ai(14.0, 1.0, 0.0, True)
    assert f.s[3] == pytest.approx(12.0)


def test_speed_model_can_be_switched_off_but_stops_still_count():
    f = make(use_ai_speed=False)
    f.s[3], f.P[3, 3] = 10.0, 1.0
    f.update_ai(14.0, 1.0, 0.0, False)
    assert f.s[3] == 10.0
    f.update_ai(14.0, 1.0, 0.9, False)
    assert f.s[3] < 10.0


def test_copy_does_not_share_state():
    f = make()
    c = f.copy()
    c.s[0], c.P[0, 0] = 5.0, 5.0
    assert f.s[0] == 0.0 and f.P[0, 0] == 0.0


def test_local_frame_scales_longitude_by_latitude():
    frame = I.LocalFrame(60.0, 10.0)
    x, y = frame.to_xy(61.0, 11.0)
    assert y == pytest.approx(111320.0) and x == pytest.approx(55660.0, rel=1e-6)
