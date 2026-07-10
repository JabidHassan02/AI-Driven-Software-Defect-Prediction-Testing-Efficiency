import pandas as pd

from utils.preprocessing import SpearmanCorrelationFilter

X = pd.DataFrame(
    {
        "a": [1, 2, 3, 4, 5],
        "b": [1, 2, 3, 4, 5],  # Perfect positive correlation with "a"
        "c": [5, 4, 3, 2, 1],  # Perfect negative correlation with "a"
        "d": [1, 1, 1, 1, 1],  # Zero variance
    }
)

corr_filter = SpearmanCorrelationFilter(threshold=0.85)
X_transformed = corr_filter.fit_transform(X)

assert "a" in X_transformed.columns
assert len(X_transformed.columns) < len(X.columns)

print("SpearmanCorrelationFilter smoke test passed.")
