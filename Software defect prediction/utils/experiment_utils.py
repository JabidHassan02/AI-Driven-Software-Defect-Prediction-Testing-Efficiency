from __future__ import annotations

import warnings

import pandas as pd


def effective_n_splits(y, requested: int, *, minimum_required: int = 2) -> int:
    """
    Clamp stratified CV splits to the available minority-class count.
    """
    y_series = pd.Series(y).reset_index(drop=True)
    minority_count = int(y_series.value_counts().min())
    if minority_count < minimum_required:
        raise ValueError(
            f"Need at least {minimum_required} samples in each class for stratified CV."
        )
    if requested > minority_count:
        warnings.warn(
            f"n_splits={requested} is too high for minority class size {minority_count}. "
            f"Using n_splits={minority_count} instead.",
            RuntimeWarning,
            stacklevel=2,
        )
    return min(int(requested), minority_count)


def safe_scale_pos_weight(y, *, minimum: float = 1e-6, default: float = 1.0) -> float:
    """
    Compute a LightGBM/XGBoost-compatible positive-class weight that never
    falls to 0 on small or pathological folds.
    """
    y_series = pd.Series(y)
    pos = float((y_series == 1).sum())
    neg = float((y_series == 0).sum())
    if pos <= 0.0 or neg <= 0.0:
        return float(default)
    return float(max(neg / pos, minimum))
