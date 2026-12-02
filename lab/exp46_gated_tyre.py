"""exp46: trust the wheel signal more only when its calibration is strong. The tracker's calibration z score (how far the best tyre ratio
stands above the others) gates SIGMA_TREE: 8 when z >= Z_HI, else the frozen 4. Install with install(z_hi); the test wrapper does it
when EXP_TYRE_ZGATE is set."""
import tyre


def install(z_hi, strong=8.0):
    plain_pa, plain_rs = tyre.TyreModels.predict_anchored, tyre.TyreModels.predict_road_speed
    weak = tyre.TyreTracker.SIGMA_TREE

    def set_trust(self, start_row):
        self.tracker.ratio(start_row)                          # fills the calibration cache for this minute
        z = self.tracker.cal.get(start_row // 60, (None, 0.0))[1]
        self.tracker.SIGMA_TREE = strong if z >= z_hi else weak

    def predict_anchored(self, F, start_row, v0, n_seconds, relative=False):
        set_trust(self, start_row)
        return plain_pa(self, F, start_row, v0, n_seconds, relative)

    def predict_road_speed(self, F, start_row, t, v0, road_now, road_start, trust=1.0, relative=False):
        set_trust(self, start_row)
        return plain_rs(self, F, start_row, t, v0, road_now, road_start, trust, relative)

    tyre.TyreModels.predict_anchored, tyre.TyreModels.predict_road_speed = predict_anchored, predict_road_speed
