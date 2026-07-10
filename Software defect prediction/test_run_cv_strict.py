import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from utils.model_utils import run_cv


class SometimesFailClassifier(BaseEstimator, ClassifierMixin):
    fit_calls = 0

    def fit(self, X, y):
        type(self).fit_calls += 1
        if type(self).fit_calls == 1:
            raise ValueError("intentional fold failure")
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 0.4), np.full(n, 0.6)])


X = pd.DataFrame(
    {
        "wmc": np.linspace(0.0, 1.0, 20),
        "loc": np.linspace(10.0, 200.0, 20),
    }
)
y = pd.Series([0, 1] * 10)


def make_model():
    return SometimesFailClassifier()


SometimesFailClassifier.fit_calls = 0
try:
    run_cv(X, y, make_model, n_splits=4, threshold_tuning="fixed")
except RuntimeError as exc:
    assert "allow_partial_folds=True" in str(exc)
else:
    raise AssertionError("run_cv should raise when a fold fails and partial folds are disallowed.")

SometimesFailClassifier.fit_calls = 0
partial = run_cv(
    X,
    y,
    make_model,
    n_splits=4,
    threshold_tuning="fixed",
    allow_partial_folds=True,
)

assert len(partial) == 3
print("run_cv strict fold-handling test passed.")
