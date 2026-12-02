"""exp84: the anchored speed trees with exp83's best settings, in the full system (everything else as v16/v17).
  big63:   300 iterations, learning rate 0.05, 63 leaves, at least 50 rows per leaf, l2 1   (exp83: IO 17.33 -> 16.69, comma 12.58 -> 11.99 at 60 s)
  leaf200: 300 iterations, learning rate 0.05, 31 leaves, at least 200 rows per leaf, l2 5 (exp83: IO 17.25, comma 11.61)
The sigma table stays as v16 computes it. install(kind) patches idr_all_in_one_new.SpeedModels._fit_anchored."""
SETTINGS = {
    "big63": dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=50, l2_regularization=1.0),
    "leaf200": dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=5.0),
}


def install(kind):
    import idr_all_in_one_new as I
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    plain = I.SpeedModels._fit_anchored

    def _fit_anchored(self, X, y, names):
        plain(self, X, y, names)
        A, dv, _ = I.anchored_pairs(X[self.columns], y, names)
        self.anchored = HGB(random_state=4, **SETTINGS[kind]).fit(A, dv)
    I.SpeedModels._fit_anchored = _fit_anchored
