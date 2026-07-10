import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from utils.model_utils import run_cv

rng = np.random.default_rng(42)
n_samples = 240

X = pd.DataFrame(
    {
        "wmc": rng.normal(12, 4, size=n_samples),
        "cbo": rng.normal(5, 2, size=n_samples),
        "loc": rng.normal(200, 80, size=n_samples),
    }
)
X.loc[::17, "cbo"] = np.nan
y = pd.Series((0.15 * X["wmc"] + 0.2 * X["cbo"].fillna(5) + rng.normal(0, 1, n_samples) > 3.2).astype(int))


def make_model():
    return LogisticRegression(max_iter=1000, class_weight="balanced")


def make_scaler():
    return StandardScaler()


res = run_cv(
    X,
    y,
    make_model,
    scaler_factory=make_scaler,
    n_splits=4,
    threshold_tuning="train_cv",
    verbose=True,
)

assert not res.empty
assert {"f1", "auc", "pr_auc", "mcc", "threshold"}.issubset(res.columns)

print("run_cv smoke test passed.")
print(res[["f1", "auc", "mcc", "pr_auc"]].mean(numeric_only=True))
