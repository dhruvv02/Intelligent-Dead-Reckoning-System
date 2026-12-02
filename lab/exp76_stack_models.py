"""exp76: the two speed ideas that helped in exp75 (speed only), as the anchored speed model of the full system.

  stackctx: Random Forest + XGBoost, combined by a small boosted meta-model that also sees v0 and the seconds since the anchor. Base models'
            training predictions are out-of-fold (3 folds grouped by recording), so the meta-model learns how each does on recordings it did not see.
  motion:   a Random Forest classifier of the motion state (stopped, accelerating, braking, cruising) from the 89 features of each second; its
            probabilities now and their change since the anchor are extra inputs to the usual boosted trees (HGB, as in v16/v17, so only the motion
            inputs differ). Training probabilities are out-of-fold by recording.
Only the anchored model changes; the stop detector, sigma table, relative and road-aware models stay as in v16. The classes live here (not in a
__main__ script) so pickled models load in any process. install(kind) patches idr_all_in_one_new.SpeedModels._fit_anchored."""
import numpy as np

CLASSES = 4


def motion_labels(v):
    """Motion state per second from the true speed (training labels only): stopped under 0.5 m/s, else by the speed change over 2 s."""
    dv = (np.r_[v[1:], v[-1]] - np.r_[v[0], v[:-1]]) / 2
    lab = np.full(len(v), 3)
    lab[dv > 0.4] = 1
    lab[dv < -0.4] = 2
    lab[v < 0.5] = 0
    return lab


def _rf(seed=4):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=20, max_features=0.33, max_samples=0.5, n_jobs=-1, random_state=seed)


def _xgb(seed=4):
    import xgboost as xgb
    return xgb.XGBRegressor(n_estimators=600, learning_rate=0.04, max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=seed)


class StackCtx:
    """RF + XGB with a context meta-model on [p_rf, p_xgb, v0, seconds since anchor] (the last two input columns)."""

    def fit(self, A, dv, groups):
        from sklearn.ensemble import HistGradientBoostingRegressor as HGB
        from sklearn.model_selection import GroupKFold
        oof = np.zeros((len(dv), 2), np.float32)
        for tr, te in GroupKFold(3).split(A, dv, groups):
            oof[te, 0] = _rf().fit(A[tr], dv[tr]).predict(A[te])
            oof[te, 1] = _xgb().fit(A[tr], dv[tr]).predict(A[te])
        self.rf, self.xgb = _rf().fit(A, dv), _xgb().fit(A, dv)
        self.meta = HGB(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, random_state=4).fit(np.c_[oof, A[:, -2:]], dv)
        return self

    def predict(self, A):
        return self.meta.predict(np.c_[self.rf.predict(A), self.xgb.predict(A), A[:, -2:]])


class MotionAnchored:
    """Boosted trees on [F(t), F(t) - F(a), v0, t - a, P(t), P(t) - P(a)], P = motion-state probabilities of a second's 89 features."""

    def __init__(self, n_features):
        self.n = n_features

    def fit_classifier(self, F_rows, labels, groups):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import GroupKFold
        make = lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=10, max_features=0.3, max_samples=0.3, n_jobs=-1, random_state=4, class_weight="balanced_subsample")
        oof = np.zeros((len(labels), CLASSES), np.float32)
        for tr, te in GroupKFold(3).split(F_rows, labels, groups):
            oof[te] = make().fit(F_rows[tr], labels[tr]).predict_proba(F_rows[te])
        self.clf = make().fit(F_rows, labels)
        return oof

    def fit(self, A, dv, P_t, P_a):
        from sklearn.ensemble import HistGradientBoostingRegressor as HGB
        self.reg = HGB(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=4).fit(np.c_[A, P_t, P_t - P_a], dv)
        return self

    def predict(self, A):
        F_t = A[:, :self.n]
        F_a = F_t - A[:, self.n:2 * self.n]
        P_t, P_a = self.clf.predict_proba(np.nan_to_num(F_t)), self.clf.predict_proba(np.nan_to_num(F_a))
        return self.reg.predict(np.c_[A, P_t, P_t - P_a])


def install(kind):
    import idr_all_in_one_new as I
    plain = I.SpeedModels._fit_anchored

    def _fit_anchored(self, X, y, names):
        plain(self, X, y, names)                                   # keeps v16's sigma table (and a plain model, replaced below)
        A, dv, groups = I.anchored_pairs(X[self.columns], y, names)
        if kind == "stackctx":
            self.anchored = StackCtx().fit(A, dv, groups)
        elif kind == "motion":
            m = MotionAnchored(len(self.columns))
            Fx = X[self.columns].values.astype(np.float32)
            labels = np.concatenate([motion_labels(y[names == n]) for n in np.unique(names)])
            order = np.concatenate([np.where(names == n)[0] for n in np.unique(names)])
            rec = np.array([I.recording(n) for n in names[order]])
            P = np.zeros((len(y), CLASSES), np.float32)
            P[order] = m.fit_classifier(np.nan_to_num(Fx[order]), labels, rec)
            # the same pairs anchored_pairs drew (same seed and order), with each row's second t and anchor a
            rng = np.random.default_rng(0)
            Pt, Pa = [], []
            for n in np.unique(names):
                idx = np.where(names == n)[0]
                if len(idx) < I.ANCHOR_MAX_S + 20:
                    continue
                t = np.repeat(np.arange(I.ANCHOR_MAX_S + 10, len(idx)), 2)
                a = t - rng.integers(1, I.ANCHOR_MAX_S + 1, len(t))
                Pt.append(P[idx[t]]); Pa.append(P[idx[a]])
            self.anchored = m.fit(A, dv, np.vstack(Pt), np.vstack(Pa))
    I.SpeedModels._fit_anchored = _fit_anchored
