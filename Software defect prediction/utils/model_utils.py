from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import joblib
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

from .experiment_utils import effective_n_splits
from .metrics import evaluate_binary, get_optimal_threshold
from .preprocessing import SpearmanCorrelationFilter


def _to_numeric_frame(X: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)

    X_cast = X.copy()
    for col in X_cast.columns:
        if not pd.api.types.is_numeric_dtype(X_cast[col]):
            converted = pd.to_numeric(X_cast[col], errors="coerce")
            if converted.notna().any():
                X_cast[col] = converted

    X_num = X_cast.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    if X_num.shape[1] == 0:
        raise ValueError("X has no numeric features after filtering.")
    return X_num


def _to_binary_target(y, expected_len: int) -> pd.Series:
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError("Target dataframe must contain exactly one column.")
        y = y.iloc[:, 0]

    y_series = pd.Series(y).reset_index(drop=True)
    if len(y_series) != expected_len:
        raise ValueError(f"Length mismatch: X has {expected_len} rows, y has {len(y_series)}.")

    if pd.api.types.is_numeric_dtype(y_series):
        y_num = pd.to_numeric(y_series, errors="coerce").fillna(0)
        y_bin = (y_num > 0).astype(int)
    else:
        y_str = y_series.astype(str).str.strip().str.lower()
        y_num = pd.to_numeric(y_str, errors="coerce")
        y_bin = pd.Series(0, index=y_series.index, dtype=int)
        y_bin.loc[y_num.notna()] = (y_num.loc[y_num.notna()] > 0).astype(int)
        y_bin.loc[y_num.isna()] = y_str.loc[y_num.isna()].isin(
            {"true", "t", "yes", "y", "1", "buggy", "defective"}
        ).astype(int)

    if y_bin.nunique() < 2:
        raise ValueError("Target must contain both classes for stratified CV.")

    return y_bin.astype(int)


def _build_pipeline(
    model_factory: Callable[[], object],
    resampler_factory: Optional[Callable[[], object]],
    scaler_factory: Optional[Callable[[], object]],
    corr_threshold: float,
    use_corr_filter: bool,
) -> ImbPipeline:
    steps = [("imputer", SimpleImputer(strategy="median"))]

    if use_corr_filter:
        steps.append(("corr_filter", SpearmanCorrelationFilter(threshold=corr_threshold)))

    if scaler_factory is not None:
        scaler = scaler_factory()
        if scaler is not None:
            steps.append(("scaler", scaler))

    if resampler_factory is not None:
        sampler = resampler_factory()
        if sampler is not None:
            steps.append(("sampler", sampler))

    steps.append(("clf", model_factory()))
    return ImbPipeline(steps)


def _predict_scores(pipe: ImbPipeline, X: pd.DataFrame) -> Optional[np.ndarray]:
    if hasattr(pipe, "predict_proba"):
        proba = np.asarray(pipe.predict_proba(X))
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1].astype(float)
        return proba.reshape(-1).astype(float)

    if hasattr(pipe, "decision_function"):
        decision = np.asarray(pipe.decision_function(X)).reshape(-1).astype(float)
        if decision.size == 0:
            return None
        span = float(np.ptp(decision))
        if span <= 1e-12:
            return np.full(decision.shape, 0.5, dtype=float)
        return (decision - decision.min()) / span

    return None


def _estimate_threshold_from_training(
    pipe_template: ImbPipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    metric: str,
    inner_splits: int,
    random_state: int,
) -> float:
    max_inner = int(y_train.value_counts().min())
    if max_inner < 2:
        return 0.5

    n_inner = min(max_inner, inner_splits)
    if n_inner < 2:
        return 0.5

    inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=random_state)
    oof_scores = np.full(len(y_train), np.nan, dtype=float)

    for inner_train_idx, inner_valid_idx in inner_cv.split(X_train, y_train):
        inner_pipe = clone(pipe_template)
        inner_pipe.fit(X_train.iloc[inner_train_idx], y_train.iloc[inner_train_idx])
        scores = _predict_scores(inner_pipe, X_train.iloc[inner_valid_idx])
        if scores is None:
            return 0.5
        oof_scores[inner_valid_idx] = scores

    valid_mask = ~np.isnan(oof_scores)
    if valid_mask.sum() == 0 or y_train.iloc[valid_mask].nunique() < 2:
        return 0.5

    return float(
        get_optimal_threshold(
            y_train.iloc[valid_mask],
            oof_scores[valid_mask],
            metric=metric,
            default_threshold=0.5,
        )
    )


def run_cv(
    X: pd.DataFrame,
    y: pd.Series,
    model_factory: Callable[[], object],
    resampler_factory: Optional[Callable[[], object]] = None,
    scaler_factory: Optional[Callable[[], object]] = None,
    n_splits: int = 5,
    random_state: int = 42,
    save_models_dir: Optional[Path] = None,
    save_each_fold: bool = False,
    verbose: bool = False,
    corr_threshold: float = 0.85,
    use_corr_filter: bool = True,
    threshold_tuning: str = "fixed",
    threshold_metric: str = "f1",
    inner_threshold_splits: int = 3,
    raise_on_error: bool = False,
    allow_partial_folds: bool = False,
) -> pd.DataFrame:
    """
    Cross-validation runner for defect prediction experiments.

    `threshold_tuning` values:
    - "fixed": use 0.5
    - "train_cv": tune threshold on train-fold only (leak-free)
    - "test_pr_curve": legacy behavior (uses test fold; optimistic)
    """
    X_df = _to_numeric_frame(X).reset_index(drop=True)
    y_series = _to_binary_target(y, expected_len=len(X_df))

    n_splits_eff = effective_n_splits(y_series, n_splits)
    outer_cv = StratifiedKFold(n_splits=n_splits_eff, shuffle=True, random_state=random_state)

    if save_models_dir is not None and save_each_fold:
        save_models_dir = Path(save_models_dir)
        save_models_dir.mkdir(parents=True, exist_ok=True)

    fold_results = []
    fold_errors: list[tuple[int, str]] = []
    iterator = outer_cv.split(X_df, y_series)
    if verbose:
        iterator = tqdm(iterator, total=n_splits_eff, desc="CV Folds")

    for fold_idx, (train_idx, test_idx) in enumerate(iterator):
        X_train = X_df.iloc[train_idx]
        X_test = X_df.iloc[test_idx]
        y_train = y_series.iloc[train_idx]
        y_test = y_series.iloc[test_idx]

        pipe = _build_pipeline(
            model_factory=model_factory,
            resampler_factory=resampler_factory,
            scaler_factory=scaler_factory,
            corr_threshold=corr_threshold,
            use_corr_filter=use_corr_filter,
        )

        try:
            threshold = 0.5
            if threshold_tuning == "train_cv":
                threshold = _estimate_threshold_from_training(
                    pipe_template=pipe,
                    X_train=X_train,
                    y_train=y_train,
                    metric=threshold_metric,
                    inner_splits=inner_threshold_splits,
                    random_state=random_state + fold_idx,
                )
            elif threshold_tuning not in {"fixed", "test_pr_curve"}:
                raise ValueError(f"Unknown threshold_tuning value: {threshold_tuning}")

            pipe.fit(X_train, y_train)
            y_scores = _predict_scores(pipe, X_test)

            if y_scores is None:
                y_pred = np.asarray(pipe.predict(X_test), dtype=int).reshape(-1)
                threshold_used = float("nan")
            else:
                if threshold_tuning == "test_pr_curve":
                    threshold = float(
                        get_optimal_threshold(
                            y_test,
                            y_scores,
                            metric=threshold_metric,
                            default_threshold=0.5,
                        )
                    )
                y_pred = (y_scores >= threshold).astype(int)
                threshold_used = float(threshold)

            res = evaluate_binary(y_test, y_pred, y_scores)
            res["fold"] = fold_idx
            res["threshold"] = threshold_used
            res["train_size"] = int(len(train_idx))
            res["test_size"] = int(len(test_idx))
            res["test_defect_ratio"] = float(y_test.mean())
            fold_results.append(res)

            if save_models_dir is not None and save_each_fold:
                model_artifact = {"pipeline": pipe, "threshold": threshold_used}
                joblib.dump(model_artifact, save_models_dir / f"fold_{fold_idx}.joblib")

        except Exception as exc:
            if raise_on_error:
                raise
            fold_errors.append((fold_idx, str(exc)))
            if verbose:
                print(f"Fold {fold_idx} failed: {exc}")
            continue

    if fold_errors and not allow_partial_folds:
        preview = "; ".join(
            f"fold {fold_idx}: {message}" for fold_idx, message in fold_errors[:3]
        )
        if len(fold_errors) > 3:
            preview += f"; +{len(fold_errors) - 3} more"
        raise RuntimeError(
            f"{len(fold_errors)} CV fold(s) failed out of {n_splits_eff}. "
            f"Set allow_partial_folds=True to keep partial results. Errors: {preview}"
        )

    return pd.DataFrame(fold_results)
