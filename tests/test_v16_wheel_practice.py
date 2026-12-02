"""The wheel signal and practice outages, on synthetic vibration and fake speed models with a known error."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

import config  # noqa: F401, E402
import practice as P  # noqa: E402
import tyre as T  # noqa: E402

RATIO = 0.5                                                # 2 m tyre: at 20 m/s the wheel turns at 10 Hz


def freq_axis():
    win = 4 * T.FS
    freqs = np.fft.rfftfreq(win * T.PAD, 1 / T.FS)
    return freqs[(freqs >= T.FMIN) & (freqs <= T.FMAX)]


def row_with_wheel(f, speed, ratio=RATIO):
    row = np.zeros(len(f), np.float32)
    for k in T.HARMONICS:
        i = int(round((k * ratio * speed - f[0]) / (f[1] - f[0])))
        if 0 <= i < len(f):
            row[i] = 3.0
    return row


def wheel_signal(speed_per_second, ratio=RATIO, seed=0, amplitude=0.3, noise=0.1):
    """100 Hz vibration: wheel harmonics at ratio x speed, plus noise."""
    speed = np.repeat(speed_per_second, T.FS)
    phase = 2 * np.pi * np.cumsum(ratio * speed) / T.FS
    rng = np.random.default_rng(seed)
    return amplitude * (np.sin(phase) + 0.7 * np.sin(2 * phase) + 0.5 * np.sin(3 * phase)) + rng.normal(0, noise, len(speed))


def test_comb_peaks_at_the_true_speed():
    f = freq_axis()
    scores = T.comb(row_with_wheel(f, 22.0), f, RATIO)
    assert T.SPEEDS[np.argmax(scores)] == pytest.approx(22.0, abs=0.15)


def test_comb_needs_all_the_harmonics_not_one_strong_peak():
    f = freq_axis()
    row = np.zeros(len(f), np.float32)
    row[int(round((11.0 - f[0]) / (f[1] - f[0])))] = 4.0   # one peak at 22 m/s's first harmonic; the other three (22, 33, 44 Hz) are silent
    assert T.comb(row, f, RATIO, np.array([22.0]))[0] == pytest.approx(1.0)


def test_comb_stays_finite_when_harmonics_leave_the_spectrum():
    f = freq_axis()
    assert np.isfinite(T.comb(np.zeros(len(f), np.float32), f, RATIO, np.array([0.1, 44.9]))).all()


def test_spectrogram_has_one_row_per_second_after_the_window_and_finds_a_tone():
    t = np.arange(40 * T.FS) / T.FS
    S, f = T.flat_spectrogram(np.sin(2 * np.pi * 12.0 * t), 40)
    assert S.shape[0] == 36
    assert f[np.argmax(S[-1])] == pytest.approx(12.0, abs=0.5)


def test_spectrogram_rows_use_only_the_past():
    signal = np.random.default_rng(0).normal(0, 1, 40 * T.FS)
    changed = signal.copy()
    changed[20 * T.FS:] = 0.0
    a, _ = T.flat_spectrogram(signal, 40)
    b, _ = T.flat_spectrogram(changed, 40)
    assert np.array_equal(a[:17], b[:17]) and not np.array_equal(a[17], b[17])       # row i's window ends at second 4 + i


def test_calibration_recovers_the_tyre_from_known_speeds():
    f = freq_axis()
    speed = np.linspace(8.0, 30.0, 200)
    S = np.array([row_with_wheel(f, v) for v in speed])
    ratio, z, _ = T.calibrate(S, f, speed, np.arange(200))
    assert ratio == pytest.approx(RATIO, abs=0.003) and z > 3


def test_calibration_needs_enough_moving_seconds():
    f = freq_axis()
    S = np.zeros((20, len(f)))
    assert T.calibrate(S, f, np.full(20, 10.0), np.arange(20))[0] is None
    assert T.calibrate(np.zeros((100, len(f))), f, np.full(100, 1.0), np.arange(100))[0] is None      # all below the moving limit


def fast_drive(seconds=300):
    return 25.0 + 4.0 * np.sin(np.arange(seconds) / 20.0)


def test_tracker_learns_the_tyre_from_gps_and_only_after_enough_history():
    speed = fast_drive()
    tracker = T.TyreTracker(wheel_signal(speed), speed)
    assert tracker.ratio(10) is None
    assert tracker.ratio(290) == pytest.approx(RATIO, abs=0.005)


def test_tracker_corrects_trees_that_are_off_above_the_gate():
    speed = fast_drive()
    tracker = T.TyreTracker(wheel_signal(speed), speed)
    state = tracker.start(240, speed[240])
    errors = [abs(tracker.step(state, s, speed[s] + 3.0) - speed[s]) for s in range(241, 295)]    # trees 3 m/s too fast
    assert np.mean(errors[10:]) < 1.0


def test_tracker_leaves_slow_speeds_to_the_trees():
    speed = fast_drive()
    tracker = T.TyreTracker(wheel_signal(speed), speed)
    state = tracker.start(240, 8.0)
    assert tracker.step(state, 241, 9.0) == 9.0


def test_tracker_without_a_clear_tyre_returns_the_trees_unchanged():
    speed = fast_drive()
    tracker = T.TyreTracker(np.random.default_rng(1).normal(0, 0.1, len(speed) * T.FS), speed)
    state = tracker.start(240, speed[240])
    assert state["ratio"] is None and tracker.step(state, 241, 17.5) == 17.5


def test_remembered_tyre_is_used_when_nothing_clear_is_heard():
    speed = fast_drive()
    tracker = T.TyreTracker(np.random.default_rng(1).normal(0, 0.1, len(speed) * T.FS), speed, remembered_ratio=0.47)
    assert tracker.ratio(240) == 0.47


@pytest.mark.parametrize("n, want", [(10, 1.0), (40, 1.6)])
def test_practice_correction_is_shrunk_while_practice_is_short(n, want):
    real, said = np.full((n, 30), 20.0), np.full((n, 30), 18.0)      # n / (n + 10) x 2 m/s
    assert P.from_practice(real, said) == pytest.approx(np.full(30, want))


class FakeModels:
    """Always 2 m/s below the given anchor speed."""
    anchored_road = None

    def predict_anchored(self, F, start, v0, n, relative=False):
        return np.full(n, max(v0 - 2.0, 0.0)), np.ones(n)

    def predict_road_speed(self, F, start, t, v0, now, then, trust=1.0, relative=False):
        return max(v0 - 2.0, 0.0)


def lively_gps(seconds=800, level=20.0):
    return level + 0.1 * (np.arange(seconds) % 2)          # changes every second, as real fixes do


def test_practice_is_skipped_when_fixes_are_rare():
    gps = np.repeat(20.0 + np.arange(80), 10)              # a change only every 10 s: 0.1 per second
    assert P.PracticeModels(FakeModels(), gps).skip(700)
    assert not P.PracticeModels(FakeModels(), lively_gps()).skip(700)


def test_practice_is_skipped_at_the_start_and_when_the_wheel_tracker_covers_it():
    m = P.PracticeModels(FakeModels(), lively_gps())
    assert m.skip(0)
    m.tracker_covers = lambda start: True
    assert m.skip(700)


def test_practice_measures_and_removes_a_steady_error():
    gps = lively_gps()
    m = P.PracticeModels(FakeModels(), gps)
    F = np.zeros((800, 3), np.float32)
    speed, _ = m.predict_anchored(F, 700, 20.0, 60)
    assert speed == pytest.approx(np.full(60, 18.0 + 40 / 50 * 2.0), abs=0.1)


def test_practice_uses_no_gps_from_after_the_outage_starts():
    gps = lively_gps()
    changed = gps.copy()
    changed[700:] = 99.0
    F = np.zeros((800, 3), np.float32)
    a = P.PracticeModels(FakeModels(), gps).correction(F, 700)
    b = P.PracticeModels(FakeModels(), changed).correction(F, 700)
    assert a == pytest.approx(b)


def test_practice_does_not_correct_the_relative_model():
    m = P.PracticeModels(FakeModels(), lively_gps())
    speed, _ = m.predict_anchored(np.zeros((800, 3), np.float32), 700, 20.0, 60, relative=True)
    assert speed == pytest.approx(np.full(60, 18.0))
