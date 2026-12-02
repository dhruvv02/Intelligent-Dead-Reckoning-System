"""The road map and particle filter on a small T junction, and the speed features on signals with a known answer."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib
matplotlib.use("Agg")
import networkx as nx
import numpy as np
import pandas as pd
import pytest

import config  # noqa: F401, E402
import idr_all_in_one_new as I  # noqa: E402

LAT0, LON0 = 31.0, 75.0
FRAME = I.LocalFrame(LAT0, LON0)


def lat_lon(x, y):
    return LAT0 + y / I.M_PER_DEG, LON0 + x / FRAME.kx


def write_graph(path, nodes, roads):
    G = nx.DiGraph()
    for name, (x, y, ways) in nodes.items():
        lat, lon = lat_lon(x, y)
        G.add_node(name, x=lon, y=lat, street_count=ways)
    for u, v, tags in roads:
        G.add_edge(u, v, **tags)
        G.add_edge(v, u, **tags)
    nx.write_graphml(G, path)
    return path


@pytest.fixture
def junction(tmp_path):
    """A road north to a T at 1000 m, then east or west for 2 km."""
    nodes = {"S": (0.0, 0.0, 1), "T": (0.0, 1000.0, 3), "E": (2000.0, 1000.0, 1), "W": (-2000.0, 1000.0, 1)}
    roads = [("S", "T", {"highway": "primary", "maxspeed": "60"}), ("T", "E", {"highway": "residential"}), ("T", "W", {"highway": "residential"})]
    return I.RoadGraph(write_graph(tmp_path / "t.graphml", nodes, roads), FRAME)


def edge(road, bearing):
    return next(e for e in range(road.E) if abs(I.wrap(road.edge_bearing[e] - bearing)) < 0.05 and road.length[e] > 0)


def test_map_has_two_way_roads_with_true_lengths_and_directions(junction):
    assert junction.E == 6
    north = edge(junction, 0.0)
    assert junction.length[north] == pytest.approx(1000.0, abs=1.0)
    bearings = np.round(np.degrees(junction.edge_bearing)).astype(int) % 360
    assert sorted(bearings.tolist()) == [0, 90, 90, 180, 270, 270]


def test_locate_turns_metres_along_a_road_into_a_place(junction):
    north = edge(junction, 0.0)
    start_y = junction.locate(north, 0.0)[1]
    x, y, b = junction.locate(north, 300.0)
    assert x == pytest.approx(0.0, abs=1.0) and y - start_y == pytest.approx(300.0, abs=0.5) and b == pytest.approx(0.0, abs=0.01)


def test_nearby_roads_are_found_only_going_the_right_way(junction):
    near = junction.start_candidates(5.0, 300.0, 0.0, radius=30.0)
    assert len(near) >= 1 and all(abs(I.wrap(junction.edge_bearing[int(c[0])])) < 0.05 for c in near)
    assert min(c[2] for c in near) == pytest.approx(5.0, abs=0.5)
    back = junction.start_candidates(5.0, 300.0, math.pi, radius=30.0)
    assert all(abs(I.wrap(junction.edge_bearing[int(c[0])] - math.pi)) < 0.05 for c in back)


def test_no_road_is_found_far_from_the_map(junction):
    assert junction.start_candidates(900.0, 300.0, 0.0, radius=30.0) == []


def test_road_features_read_the_tags(junction):
    north = edge(junction, 0.0)
    f = junction.features(north, 100.0)
    assert f[0] == 20.0 and f[1] == pytest.approx(60 / 3.6) and f[2] == pytest.approx(900.0, abs=2.0) and f[3] == pytest.approx(1000.0, abs=2.0)


@pytest.mark.parametrize("tags, want", [({"highway": "motorway", "maxspeed": "65 mph"}, (31, 65 * 0.447)), ({"highway": "unknown_kind"}, (12, None)), ({"highway": "['residential', 'service']"}, (9, None))])
def test_road_tags_understand_units_and_defaults(tags, want):
    speed, limit = I.road_tags(tags)
    assert speed == want[0]
    assert (math.isnan(limit) if want[1] is None else limit == pytest.approx(want[1]))


def test_a_missing_map_file_means_no_map(tmp_path, monkeypatch):
    monkeypatch.setattr(I, "MAP_DIR", tmp_path)
    assert I.RoadGraph.load("nothing_here", FRAME) is None


def drive_through_the_t(road, turn, seed=0):
    """Starts 800 m up the road at 20 m/s. After the junction the measured heading says which way the car went."""
    pf = I.MapParticleFilter(road, 0.0, 800.0, 0.0, 5.0, np.random.default_rng(seed))
    assert pf.ok
    y, est, truth = 800.0, None, None
    for second in range(40):
        y += 20.0
        heading = 0.0 if y < 1000.0 else turn
        est = pf.step(20.0, heading)
        along = max(y - 1000.0, 0.0)
        truth = (math.sin(turn) * along, min(y, 1000.0))
    return est, truth, pf


@pytest.mark.parametrize("turn", [math.pi / 2, -math.pi / 2])
def test_particles_follow_the_turn_the_heading_shows(junction, turn):
    est, truth, _ = drive_through_the_t(junction, turn)
    assert math.hypot(est[0] - truth[0], est[1] - truth[1]) < 40.0


def test_particles_end_up_sure_of_the_road_they_took(junction):
    _, _, pf = drive_through_the_t(junction, math.pi / 2)
    bearing, mass = pf.road_direction()
    assert bearing == pytest.approx(math.pi / 2, abs=0.05) and mass > 0.9
    assert pf.road_here()[0] == 9.0                        # residential


def test_particles_with_no_road_nearby_report_it(junction):
    assert not I.MapParticleFilter(junction, 900.0, 300.0, 0.0, 5.0, np.random.default_rng(0)).ok


def test_a_fast_car_is_not_believed_on_a_residential_street(tmp_path):
    nodes = {"A": (0.0, 0.0, 1), "B": (0.0, 20000.0, 1), "C": (15.0, 0.0, 1), "D": (15.0, 20000.0, 1)}
    roads = [("A", "B", {"highway": "residential"}), ("C", "D", {"highway": "motorway"})]
    road = I.RoadGraph(write_graph(tmp_path / "p.graphml", nodes, roads), FRAME)
    pf = I.MapParticleFilter(road, 7.5, 100.0, 0.0, 10.0, np.random.default_rng(0))
    for _ in range(5):
        pf.step(30.0, 0.0)                                 # 30 m/s is over 1.4 x 9 m/s for residential, not for 31 m/s motorway
    assert pf.road_here()[0] == 31.0 and pf.road_direction()[1] > 0.9


def steady(n=600):
    return np.zeros(n), np.zeros(n), np.full(n, 9.81), np.zeros(n), np.zeros(n), np.zeros(n)


def test_a_still_phone_has_no_motion_signals():
    s = I.motion_signals(*steady())
    assert np.abs(s["vert"]).max() < 1e-9 and np.abs(s["horiz"]).max() < 1e-9 and s["rot"].max() == 0.0


def test_vertical_shaking_shows_as_vertical_not_horizontal():
    ax, ay, az, gx, gy, gz = steady()
    az = az + 0.5 * np.sin(np.arange(600) * 2 * np.pi * 2.0 / I.HZ)
    s = I.motion_signals(ax, ay, az, gx, gy, gz)
    assert np.std(s["vert"][200:]) > 0.3 and np.std(s["horiz"][200:]) < 0.01


def test_rotation_signal_is_the_size_of_the_gyro_reading():
    ax, ay, az, gx, gy, gz = steady()
    s = I.motion_signals(ax, ay, az, gx + 0.3, gy + 0.4, gz)
    assert s["rot"][0] == pytest.approx(0.5)


def test_rolling_features_look_only_at_the_past_window():
    sig = {"vert": np.r_[np.zeros(100), np.ones(100)], "horiz": np.zeros(200), "rot": np.zeros(200)}
    f = I.features_from_signals(sig)
    assert f["vert_mean_2s"].iloc[99] == 0.0               # the change at row 100 cannot show at row 99
    assert f["vert_mean_2s"].iloc[110] == pytest.approx(0.55)      # 11 ones in the last 20 rows
    assert f["vert_peak_2s"].iloc[100] == 1.0


def test_turn_speed_feature_is_lateral_acceleration_over_turn_rate():
    sig = {"vert": np.zeros(100), "horiz": np.full(100, 2.0), "rot": np.full(100, 0.2)}
    f = I.features_from_signals(sig)
    assert f["turn_speed_5s"].iloc[-1] == pytest.approx(10.0) and f["turning_share_5s"].iloc[-1] == 1.0


def test_frequency_features_find_the_shaking_frequency():
    az = 9.81 + np.sin(np.arange(600) * 2 * np.pi * 2.5 / I.HZ)
    n = np.zeros(600)
    d = pd.DataFrame({"ax": n, "ay": n, "az": az, "gx": n, "gy": n, "gz": n})
    f = I.frequency_features(d)
    last = f.iloc[-1]
    assert last["vert_share_2.0-3.0Hz"] > 0.8 and last["vert_centre_freq"] == pytest.approx(2.5, abs=0.3)


def test_a_pothole_is_a_jolt_far_above_recent_vibration():
    rng = np.random.default_rng(0)
    az = 9.81 + rng.normal(0, 0.05, 300)
    az[200] += 5.0
    n = np.zeros(300)
    bumps = I.detect_bumps(pd.DataFrame({"ax": n, "ay": n, "az": az, "gx": n, "gy": n, "gz": n}))
    assert bumps[200] and bumps[:150].sum() == 0


def test_anchored_rows_carry_now_change_speed_and_time():
    F = np.array([[1.0, 2.0], [3.0, 5.0], [7.0, 11.0]], np.float32)
    row = I.anchored_rows(F, np.array([10.0, 20.0, 30.0]), np.array([2]), np.array([0]))
    assert row[0].tolist() == [7.0, 11.0, 6.0, 9.0, 10.0, 2.0]


def test_relative_rows_are_the_same_whatever_the_phones_scale():
    F = np.array([[1.0, 2.0], [3.0, 5.0], [7.0, 11.0]], np.float32) + 10
    v, t, a = np.array([10.0, 20.0, 30.0]), np.array([2]), np.array([0])
    one, two = I.anchored_rows(F, v, t, a, relative=True), I.anchored_rows(F * 4, v, t, a, relative=True)
    assert one[0, :2] == pytest.approx(two[0, :2], abs=1e-3)
