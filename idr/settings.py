"""Every tuned value of the v16 system, in one place."""
HZ = 10                                    # samples per second
M_PER_DEG = 111_320.0
RECALIBRATE_EVERY_S = 60

# speed models
FEATURE_WINDOWS_S = (2, 5, 15, 45)
ANCHOR_MAX_S = 120
N_ROAD_FEATURES = 5
OUTAGE_ACCEL_SIGMA = 2.0

# gyro and compass calibration
GYRO_LEARN_R2, GYRO_LEARN_PAIRS, GYRO_MIN_R2 = 0.7, 30, 0.3
GYRO_PRIOR_WEIGHT = 1.0
GYRO_USELESS_TURNS, GYRO_USELESS_R2 = 8.0, 0.2
GPS_GATE_PAIRS, GPS_GATE_TURN_RAD, GPS_GATE_CORR = 10, 0.1, 0.7
GPS_GATE_SLOPE = (0.6, 1.4)
GRAVITY_BIAS_PAIRS, GRAVITY_BIAS_SIGMAS = 30, 3.0
AXIS_AGREEMENT = 0.9

# sensor health
HEALTH_WINDOW_S, HEALTH_FROZEN_LIMIT = 120, 0.5

# stop detector self-check, and the own-car detector that can replace it
STOP_CHECK_HISTORY_S, STOP_CHECK_MIN_SECONDS, STOP_CHECK_MOVING, STOP_CHECK_FALSE_LIMIT = 600, 60, 3.0, 0.05
OWN_STOP_MIN_STOPPED_S, OWN_STOP_MIN_MOVING_S, OWN_STOP_STILL, OWN_STOP_MOVING = 20, 60, 0.5, 3.0

# where an outage starts from
START_FIX_MAX_ACCURACY_M, START_COURSE_DIFF_DEG = 30.0, 10.0
FIX_CHECK_M, FIX_CHECK_SHARE, FIX_CHECK_FIXES, FIX_CHECK_WINDOW_S = 60.0, 0.25, 3, 60.0
ANCHOR_GOOD_ACCURACY_M, ANCHOR_BAD_ACCURACY_M, ANCHOR_LOOK_BACK_S = 30.0, 50.0, 120

# self-check of the speed source
AI_CHECK_HISTORY_S, AI_CHECK_MARGIN, AI_CHECK_PRIOR, AI_CHECK_MIN_PAIRS = 600, 0.8, 200.0, 50

# OBD speed
OBD_ROUND_KMH, OBD_SCALE_ERROR, OBD_SIGMA = 1.0, 0.02, 0.3

# road map particle filter
MAP_PARTICLES = 2000
MAP_HEADING_SIGMA_DEG, MAP_HEADING_OFFSET_SD = 15.0, 10.0
MAP_SPEED_SCALE_SD, OBD_MAP_SPEED_SCALE_SD = 0.08, 0.03
MAP_FALLBACK_FIT, MAP_RESTART_SD, MAP_RETRY_S, MAP_SPEED_FIT = 0.2, 50.0, 5, 1.4
COMPASS_ROAD_VOTE_DEG, COMPASS_ROAD_TRUST_DEG, COMPASS_DOUBT_S, COMPASS_CLEAN_FIELD, COMPASS_ROAD_MASS = 25.0, 20.0, 5, 0.3, 0.5
GPS_RETURN_DRIFT = 0.3
CLASS_SPEED = {"motorway": 31, "trunk": 26, "primary": 20, "secondary": 17, "tertiary": 14, "unclassified": 12, "residential": 9, "living_street": 5, "service": 5, "motorway_link": 18, "trunk_link": 15, "primary_link": 12, "secondary_link": 10, "tertiary_link": 9}   # typical speed, m/s


class FilterSettings:
    """One way of running the Kalman filter. The named methods below switch parts on and off to show what each adds."""
    accel_sigma = 0.3
    turn_sigma = 0.01
    turn_scale_sigma = 0.15
    gps_speed_sigma = 0.5
    gps_course_sigma_deg = 8.0
    gps_gate = 30.0
    compass_min_sigma_deg = 8.0
    compass_gate = 9.0
    compass_field_tolerance = 0.3
    compass_in_outage = False
    compass_lost_after = 3
    stop_probability = 0.7
    stop_max_braking = 5.0
    bump_distrust = 3.0
    use_compass = True
    use_ai_speed = True
    use_ai_sigma = True
    fixed_ai_sigma = 3.5
    use_stop_detector = True
    use_anchored_ai = True
    use_map = False
    speed_source = "phone"

    def __init__(self, **changes):
        for k, v in changes.items():
            if not hasattr(self, k):
                raise ValueError(f"unknown filter setting {k}")
            setattr(self, k, v)


FULL, MAP, VEH_MAP = "5 FULL", "6 FULL+map", "8 vehicle speed+map"
METHODS = {
    "2 gyro": FilterSettings(use_compass=False, use_ai_speed=False, use_stop_detector=False, use_anchored_ai=False),
    FULL: FilterSettings(accel_sigma=OUTAGE_ACCEL_SIGMA),
    MAP: FilterSettings(use_map=True, accel_sigma=OUTAGE_ACCEL_SIGMA),
    VEH_MAP: FilterSettings(use_map=True, speed_source="vehicle", use_stop_detector=False, bump_distrust=1.0, accel_sigma=OUTAGE_ACCEL_SIGMA),
}
