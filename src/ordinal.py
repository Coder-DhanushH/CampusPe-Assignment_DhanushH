"""
Ordinal model = TWO binary classifiers (simple and explainable):
    p1 = P(label >= Partially Suitable)      p2 = P(label >= Suitable)
    p2 is forced to be <= p1 (a candidate cannot be more likely Suitable than Partial-or-better)
    score = 50 * (p1 + p2)      -> 0..100:  both ~0 => 0,  p1=1,p2=0 => 50,  both 1 => 100
Why not a plain 3-class classifier? The labels are ORDERED (Unsuitable < Partial < Suitable),
and one number (the score) falls out naturally.

Tree models get MONOTONE constraints from domain knowledge: more verified requirements can never
lower the score, a bigger experience/education gap can never raise it. This is what makes the
behaviour tests (adding a required skill never lowers the score) meaningful.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MONOTONE = {"mand_verified": 1, "mand_mentioned": 1, "mand_signal": 1, "pref_verified": 1,
            "pref_mentioned": 1, "exp_ratio": 1, "exp_gap_years": -1, "edu_met": 1, "edu_gap": -1}

GRID = {
    "logreg": [{"C": c} for c in (0.1, 1.0, 10.0)],
    "rf": [{"min_samples_leaf": m} for m in (1, 5, 20)],
    "hgb": [{"max_depth": d, "learning_rate": lr} for d, lr in ((2, 0.1), (3, 0.1), (3, 0.05))],
}


def make_estimator(family, params, features):
    cst = [MONOTONE.get(f, 0) for f in features]
    if family == "logreg":
        return Pipeline([("scale", StandardScaler()),
                         ("lr", LogisticRegression(C=params["C"], max_iter=3000))])
    if family == "rf":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=params["min_samples_leaf"],
                                      monotonic_cst=cst, random_state=0, n_jobs=1)
    if family == "hgb":
        return HistGradientBoostingClassifier(max_depth=params["max_depth"],
                                              learning_rate=params["learning_rate"], max_iter=200,
                                              monotonic_cst=cst, random_state=0)
    raise ValueError(family)


class OrdinalModel:
    def __init__(self, family, params, features):
        self.family, self.params, self.features = family, params, list(features)
        self.m1 = make_estimator(family, params, self.features)
        self.m2 = make_estimator(family, params, self.features)

    def fit(self, df, y):
        X = df[self.features].values
        y = np.asarray(y)
        self.m1.fit(X, (y >= 1).astype(int))
        self.m2.fit(X, (y >= 2).astype(int))
        return self

    def probs(self, df):
        X = df[self.features].values
        p1 = self.m1.predict_proba(X)[:, 1]
        p2 = np.minimum(self.m2.predict_proba(X)[:, 1], p1)      # enforce p2 <= p1
        return p1, p2

    def score(self, df):
        p1, p2 = self.probs(df)
        return 50.0 * (p1 + p2)
