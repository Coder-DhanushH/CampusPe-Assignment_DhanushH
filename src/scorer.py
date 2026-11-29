"""
FINAL scorer (Step 4). A regression head predicts the rubric score (0-100) from the pair features; the rule
layer (caps) and the 40/70 thresholds then give the final score and label.

Two families are compared on VALIDATION in src/improve.py:
  'linear' : score = intercept + sum(weight_i * feature_i), every weight forced into the 'sensible' direction
             (more evidence -> weight >= 0, bigger gap -> weight <= 0). Monotone by construction, and the learned
             weights can be read off and compared with the rubric.
  'hgb'    : gradient-boosted trees with monotone constraints.
Why a regression head and not 50*(p1+p2)? That score saturated near 0/100 (error ~18 points) and made 40
mean 'p1 >= 0.8', pushing Partial candidates to Unsuitable.
The ordinal classifiers are kept ONLY to report class probabilities (confidence); they never set the score.

tfidf_sim is not a scorer feature: the linear model gave it weight 0.00 (tie on validation), and its
scale shifts with the vocabulary of unseen categories.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from src.features import FEATURE_NAMES
from src.ordinal import MONOTONE

SCORER_FEATURES = [f for f in FEATURE_NAMES if f != "tfidf_sim"]


class RegressionScorer:
    def __init__(self, family="linear", depth=2, lr=0.1, features=None):
        self.family = family
        self.features = list(features or SCORER_FEATURES)
        self.params = dict(family=family, depth=depth, lr=lr, n_features=len(self.features))
        # -1 for 'more is worse' features (flipped so that ONE rule, 'weight >= 0', covers both directions)
        self.sign = np.array([MONOTONE.get(f, 0) or 1 for f in self.features], float)
        if family == "linear":
            self.m = LinearRegression(positive=True)
        else:
            self.m = HistGradientBoostingRegressor(
                max_depth=depth, learning_rate=lr, max_iter=300, random_state=0,
                monotonic_cst=[MONOTONE.get(f, 0) for f in self.features])

    def _X(self, df):
        X = df[self.features].values
        return X * self.sign if self.family == "linear" else X

    def fit(self, df, y_score):
        self.m.fit(self._X(df), np.asarray(y_score))
        return self

    def score(self, df):
        return np.clip(self.m.predict(self._X(df)), 0, 100)

    def clone(self):
        p = self.params
        return RegressionScorer(p["family"], p["depth"], p["lr"], self.features)

    def coefficients(self):
        """Linear family only: {feature: weight in score points}, plus the intercept."""
        out = {"intercept": float(self.m.intercept_)}
        out.update({f: float(c * s) for f, c, s in zip(self.features, self.m.coef_, self.sign)})
        return out
