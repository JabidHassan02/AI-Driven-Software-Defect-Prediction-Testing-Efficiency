from __future__ import annotations

import pandas as pd
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import ADASYN, BorderlineSMOTE, RandomOverSampler, SMOTE
from sklearn.base import BaseEstimator, clone


class AdaptiveResampler(BaseEstimator):
    """
    Adjust neighbor-based resamplers to the current fold's minority-class size.
    This keeps CV robust on small datasets without forcing globally tiny
    neighbor settings such as `k_neighbors=1`.
    """

    def __init__(self, base_sampler):
        self.base_sampler = base_sampler
        self.fitted_sampler_ = None

    @staticmethod
    def _minority_count(y) -> int:
        return int(pd.Series(y).value_counts().min())

    @staticmethod
    def _clamp_neighbor_value(value, minority_count: int):
        if value is None:
            return None
        return max(1, min(int(value), max(1, minority_count - 1)))

    def _adapt_sampler(self, sampler, minority_count: int):
        adapted = clone(sampler)

        for attr in ("k_neighbors", "n_neighbors", "m_neighbors"):
            if hasattr(adapted, attr):
                setattr(
                    adapted,
                    attr,
                    self._clamp_neighbor_value(getattr(adapted, attr), minority_count),
                )

        if hasattr(adapted, "smote") and adapted.smote is not None:
            adapted.smote = self._adapt_sampler(adapted.smote, minority_count)

        return adapted

    def fit_resample(self, X, y):
        minority_count = self._minority_count(y)
        if minority_count < 2:
            self.fitted_sampler_ = None
            return X, y

        self.fitted_sampler_ = self._adapt_sampler(self.base_sampler, minority_count)
        return self.fitted_sampler_.fit_resample(X, y)


def _normalize_method_name(method: str) -> str:
    return method.strip().lower().replace("-", "_")


def _sanitize_neighbor_args(kwargs):
    clean = dict(kwargs)

    if "k_neighbors" in clean and clean["k_neighbors"] is not None:
        clean["k_neighbors"] = max(1, int(clean["k_neighbors"]))

    if "n_neighbors" in clean and clean["n_neighbors"] is not None:
        clean["n_neighbors"] = max(1, int(clean["n_neighbors"]))

    return clean


def get_resampler(method: str, adaptive: bool = True, **kwargs):
    """
    Factory for resamplers with robust defaults for imbalanced defect datasets.
    """
    method_key = _normalize_method_name(method)
    params = _sanitize_neighbor_args(kwargs)
    params.setdefault("random_state", 42)

    if method_key in {"smote"}:
        sampler = SMOTE(**params)
        return AdaptiveResampler(sampler) if adaptive else sampler

    if method_key in {"borderline_smote", "smote_borderline"}:
        sampler = BorderlineSMOTE(**params)
        return AdaptiveResampler(sampler) if adaptive else sampler

    if method_key in {"adasyn"}:
        sampler = ADASYN(**params)
        return AdaptiveResampler(sampler) if adaptive else sampler

    if method_key in {"random_over", "random_oversampler", "ros"}:
        return RandomOverSampler(**params)

    if method_key in {"smote_tomek", "smotetomek"}:
        k_neighbors = params.pop("k_neighbors", None)
        if k_neighbors is not None and "smote" not in params:
            params["smote"] = SMOTE(random_state=params["random_state"], k_neighbors=k_neighbors)
        sampler = SMOTETomek(**params)
        return AdaptiveResampler(sampler) if adaptive else sampler

    if method_key in {"smote_enn", "smoteenn"}:
        k_neighbors = params.pop("k_neighbors", None)
        if k_neighbors is not None and "smote" not in params:
            params["smote"] = SMOTE(random_state=params["random_state"], k_neighbors=k_neighbors)
        sampler = SMOTEENN(**params)
        return AdaptiveResampler(sampler) if adaptive else sampler

    raise ValueError(f"Unknown resampling method: {method}")
