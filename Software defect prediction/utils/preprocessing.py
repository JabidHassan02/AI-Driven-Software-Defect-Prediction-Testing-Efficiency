from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler


class SpearmanCorrelationFilter(BaseEstimator, TransformerMixin):
    """
    Drop highly correlated numeric features based on Spearman correlation.
    """

    def __init__(self, threshold: float = 0.85):
        self.threshold = threshold
        self.to_drop_: list[str] = []
        self.columns_: list[str] = []
        self.kept_features_: list[str] = []

    @staticmethod
    def _to_frame(X, columns: Optional[list[str]] = None) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.copy()
        if columns is not None:
            return pd.DataFrame(X, columns=columns)
        return pd.DataFrame(X)

    def fit(self, X, y=None):
        X_df = self._to_frame(X)
        X_df = X_df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)

        if X_df.shape[1] == 0:
            raise ValueError("SpearmanCorrelationFilter received no numeric features.")

        self.columns_ = list(X_df.columns)

        corr_matrix = X_df.corr(method="spearman").abs()
        if corr_matrix.shape[1] <= 1:
            self.to_drop_ = []
            self.kept_features_ = self.columns_.copy()
            return self

        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        self.to_drop_ = [
            column
            for column in upper.columns
            if (upper[column] > self.threshold).any(skipna=True)
        ]
        self.kept_features_ = [column for column in self.columns_ if column not in self.to_drop_]
        return self

    def transform(self, X, y=None):
        X_df = self._to_frame(X, columns=self.columns_ if self.columns_ else None)
        if self.kept_features_:
            missing = [c for c in self.kept_features_ if c not in X_df.columns]
            if missing:
                for col in missing:
                    X_df[col] = 0.0
            return X_df.loc[:, self.kept_features_]
        return X_df.drop(columns=self.to_drop_, errors="ignore")

    def get_feature_names_out(self, input_features=None):
        if self.kept_features_:
            return np.asarray(self.kept_features_, dtype=object)
        return np.asarray(self.columns_, dtype=object)


def impute_and_scale(X: pd.DataFrame, imputer=None, scaler=None, fit: bool = True):
    """
    Impute and scale numeric features while preserving DataFrame structure.
    """
    X_cast = X.copy()
    for col in X_cast.columns:
        if not pd.api.types.is_numeric_dtype(X_cast[col]):
            converted = pd.to_numeric(X_cast[col], errors="coerce")
            if converted.notna().any():
                X_cast[col] = converted

    X_num = (
        X_cast.select_dtypes(include=[np.number])
        .replace([np.inf, -np.inf], np.nan)
    )

    if X_num.shape[1] == 0:
        raise ValueError("No numeric columns available for imputation/scaling.")

    if imputer is None:
        imputer = SimpleImputer(strategy="median")
    if scaler is None:
        scaler = MinMaxScaler()

    if fit:
        X_imp_arr = imputer.fit_transform(X_num)
        X_scaled_arr = scaler.fit_transform(X_imp_arr)
    else:
        X_imp_arr = imputer.transform(X_num)
        X_scaled_arr = scaler.transform(X_imp_arr)

    X_scaled = pd.DataFrame(X_scaled_arr, columns=X_num.columns, index=X_num.index)
    return X_scaled, imputer, scaler


def save_transformers(out_dir: Path, imputer, scaler, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(imputer, out_dir / f"{name}_imputer.joblib")
    joblib.dump(scaler, out_dir / f"{name}_scaler.joblib")
