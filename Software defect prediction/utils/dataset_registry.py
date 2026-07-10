from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from . import data_utils as _data_utils

CLEANED_ROOT = _data_utils.CLEANED_ROOT
DATA_ROOT = _data_utils.DATA_ROOT
PROJECT_ROOT = _data_utils.PROJECT_ROOT
standardize_label = _data_utils.standardize_label
DEFAULT_LABEL_CANDIDATES = getattr(
    _data_utils,
    "DEFAULT_LABEL_CANDIDATES",
    (
        "label",
        "labels",
        "defect",
        "defects",
        "bug",
        "bugs",
        "class",
        "is_defective",
        "is_buggy",
        "faulty",
        "fault",
        "problem",
        "problems",
        "target",
    ),
)

PROCESSED_ROOT = PROJECT_ROOT / "datasets" / "processed"
RESULTS_TABLE_ROOT = PROJECT_ROOT / "results" / "tables"
DEFAULT_REGISTRY_PATH = RESULTS_TABLE_ROOT / "dataset_registry.csv"

TABULAR_EXTENSIONS = {".csv", ".xlsx", ".xls"}
FAKE_DATASET_TOKENS = {"sample_submission", "submission", "holdout"}
ID_LIKE_COLUMNS = {
    "id",
    "name",
    "name.1",
    "project",
    "version",
    "release",
    "filename",
    "file",
    "filepath",
    "path",
    "module",
}
PROMISE_OO_METRICS = {
    "wmc",
    "dit",
    "noc",
    "cbo",
    "rfc",
    "lcom",
    "ca",
    "ce",
    "npm",
    "lcom3",
    "loc",
    "dam",
    "moa",
    "mfa",
    "cam",
    "ic",
    "cbm",
    "amc",
    "max_cc",
    "avg_cc",
}
NASA_MDP_METRICS = {
    "loc",
    "v(g)",
    "ev(g)",
    "iv(g)",
    "n",
    "v",
    "l",
    "d",
    "i",
    "e",
    "b",
    "t",
    "locode",
    "locomment",
    "loblank",
    "loccodeandcomment",
    "uniq_op",
    "uniq_opnd",
    "total_op",
    "total_opnd",
    "branchcount",
}


def get_curated_raw_names(raw_root: Path = DATA_ROOT) -> set[str]:
    reliable_root = raw_root / "01 - Reliable"
    scan_root = reliable_root if reliable_root.exists() else raw_root
    names = {
        path.stem.lower()
        for path in scan_root.rglob("*")
        if path.is_file() and path.suffix.lower() in TABULAR_EXTENSIONS
    }
    return names


def _is_fake_dataset_name(name: str) -> bool:
    lower_name = name.lower()
    return any(token in lower_name for token in FAKE_DATASET_TOKENS)


def _coerce_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    for col in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[col]):
            continue
        converted = pd.to_numeric(frame[col], errors="coerce")
        if converted.notna().any():
            frame[col] = converted
    return frame


def _drop_duplicate_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if df.empty:
        return df, []

    duplicated_mask = df.T.duplicated()
    removed = list(df.columns[duplicated_mask])
    return df.loc[:, ~duplicated_mask].copy(), removed


def _is_identifier_like(series: pd.Series) -> bool:
    if len(series) < 3:
        return False

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        return False

    unique_ratio = float(series.nunique(dropna=False)) / float(len(series))
    if unique_ratio < 0.98:
        return False

    values = numeric.to_numpy(dtype=float)
    if not np.allclose(values, np.round(values)):
        return False

    return bool(series.is_monotonic_increasing or series.is_monotonic_decreasing)


def sanitize_feature_frame(
    df: pd.DataFrame,
    *,
    drop_identifier_like: bool = True,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    frame = _coerce_numeric_features(df)
    removed: dict[str, list[str]] = {
        "ignored_name_columns": [],
        "non_numeric_columns": [],
        "all_missing_columns": [],
        "constant_columns": [],
        "duplicate_columns": [],
        "identifier_like_columns": [],
    }

    ignored_name_cols = [col for col in frame.columns if col.lower() in ID_LIKE_COLUMNS]
    if ignored_name_cols:
        removed["ignored_name_columns"] = ignored_name_cols
        frame = frame.drop(columns=ignored_name_cols)

    non_numeric_cols = [col for col in frame.columns if not pd.api.types.is_numeric_dtype(frame[col])]
    if non_numeric_cols:
        removed["non_numeric_columns"] = non_numeric_cols
        frame = frame.drop(columns=non_numeric_cols)

    frame = frame.replace([np.inf, -np.inf], np.nan)

    all_missing_cols = [col for col in frame.columns if frame[col].isna().all()]
    if all_missing_cols:
        removed["all_missing_columns"] = all_missing_cols
        frame = frame.drop(columns=all_missing_cols)

    constant_cols = [col for col in frame.columns if frame[col].nunique(dropna=False) <= 1]
    if constant_cols:
        removed["constant_columns"] = constant_cols
        frame = frame.drop(columns=constant_cols)

    frame, duplicate_cols = _drop_duplicate_columns(frame)
    if duplicate_cols:
        removed["duplicate_columns"] = duplicate_cols

    if drop_identifier_like:
        id_like_cols = [col for col in frame.columns if _is_identifier_like(frame[col])]
        if id_like_cols:
            removed["identifier_like_columns"] = id_like_cols
            frame = frame.drop(columns=id_like_cols)

    return frame, removed


def detect_schema_family(columns: Iterable[str]) -> str:
    normalized = {str(col).lower() for col in columns}
    oo_overlap = len(normalized & PROMISE_OO_METRICS)
    nasa_overlap = len(normalized & NASA_MDP_METRICS)

    if oo_overlap >= 6 and oo_overlap >= nasa_overlap:
        return "promise_oo"
    if nasa_overlap >= 6:
        return "nasa_mdp"
    return "custom_or_mixed"


def _fingerprint_dataset(X: pd.DataFrame, y: pd.Series) -> str:
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(X, index=False).values.tobytes())
    digest.update(pd.util.hash_pandas_object(y.reset_index(drop=True), index=False).values.tobytes())
    return digest.hexdigest()


def profile_cleaned_dataset(
    path: Path,
    *,
    curated_names: Optional[set[str]] = None,
    label_candidates=DEFAULT_LABEL_CANDIDATES,
) -> dict[str, object]:
    dataset_name = path.stem
    row: dict[str, object] = {
        "dataset": dataset_name,
        "source_file": str(path),
        "status": "include",
        "reason": "",
        "rows": 0,
        "defects": 0,
        "clean": 0,
        "defect_rate": 0.0,
        "raw_feature_count": 0,
        "clean_feature_count": 0,
        "schema_family": "unknown",
        "feature_fingerprint": "",
        "removed_features": "",
    }

    if curated_names is not None and dataset_name.lower() not in curated_names:
        row["status"] = "exclude"
        row["reason"] = "not_in_curated_raw"

    if _is_fake_dataset_name(dataset_name):
        row["status"] = "exclude"
        row["reason"] = "fake_or_submission_dataset"

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        row["status"] = "exclude"
        row["reason"] = f"read_error:{exc}"
        return row

    row["rows"] = int(len(df))
    if len(df) == 0:
        row["status"] = "exclude"
        row["reason"] = "empty_dataset"
        return row

    try:
        standardized = standardize_label(df, label_candidates=label_candidates)
    except Exception as exc:
        row["status"] = "exclude"
        row["reason"] = f"invalid_label:{exc}"
        return row

    y = pd.to_numeric(standardized["label"], errors="coerce").fillna(0).astype(int)
    row["defects"] = int((y == 1).sum())
    row["clean"] = int((y == 0).sum())
    row["defect_rate"] = float(y.mean())

    raw_features = standardized.drop(columns=["label"], errors="ignore")
    row["raw_feature_count"] = int(raw_features.shape[1])
    clean_X, removed = sanitize_feature_frame(raw_features)
    row["clean_feature_count"] = int(clean_X.shape[1])
    row["schema_family"] = detect_schema_family(clean_X.columns)
    row["removed_features"] = "; ".join(
        f"{key}:{','.join(values)}" for key, values in removed.items() if values
    )

    if y.nunique() < 2 or row["defects"] <= 0 or row["clean"] <= 0:
        row["status"] = "exclude"
        row["reason"] = "single_class_or_zero_defect_ratio"
        return row

    if clean_X.shape[1] == 0:
        row["status"] = "exclude"
        row["reason"] = "no_valid_features"
        return row

    row["feature_fingerprint"] = _fingerprint_dataset(clean_X, y)
    return row


def build_dataset_registry(
    cleaned_dir: Path = CLEANED_ROOT,
    *,
    raw_root: Path = DATA_ROOT,
    output_path: Optional[Path] = DEFAULT_REGISTRY_PATH,
    curated_only: bool = True,
) -> pd.DataFrame:
    curated_names = get_curated_raw_names(raw_root) if curated_only else None
    rows = [
        profile_cleaned_dataset(path, curated_names=curated_names)
        for path in sorted(cleaned_dir.glob("*.csv"))
    ]
    if rows:
        registry = pd.DataFrame(rows).sort_values("dataset").reset_index(drop=True)
    else:
        registry = pd.DataFrame(
            columns=[
                "dataset",
                "source_file",
                "status",
                "reason",
                "rows",
                "defects",
                "clean",
                "defect_rate",
                "raw_feature_count",
                "clean_feature_count",
                "schema_family",
                "feature_fingerprint",
                "removed_features",
            ]
        )

    if not registry.empty and "feature_fingerprint" in registry.columns:
        keepers: dict[str, str] = {}
        for fingerprint, group in registry[registry["status"] == "include"].groupby("feature_fingerprint"):
            if not fingerprint:
                continue
            ordered = sorted(
                group["dataset"].tolist(),
                key=lambda name: (
                    0 if curated_names and name.lower() in curated_names else 1,
                    0 if "__" not in name and " " not in name else 1,
                    len(name),
                    name,
                ),
            )
            keepers[fingerprint] = ordered[0]

        duplicate_mask = registry["status"] == "include"
        for idx, row in registry.loc[duplicate_mask].iterrows():
            fingerprint = str(row["feature_fingerprint"])
            keeper = keepers.get(fingerprint)
            if keeper and keeper != row["dataset"]:
                registry.at[idx, "status"] = "exclude"
                registry.at[idx, "reason"] = f"duplicate_of:{keeper}"

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        registry.to_csv(output_path, index=False)

    return registry


def load_dataset_registry(
    path: Path = DEFAULT_REGISTRY_PATH,
    *,
    rebuild_if_missing: bool = True,
) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    if not rebuild_if_missing:
        raise FileNotFoundError(path)
    return build_dataset_registry(output_path=path)


def get_experiment_dataset_names(
    path: Path = DEFAULT_REGISTRY_PATH,
    *,
    rebuild_if_missing: bool = True,
) -> list[str]:
    registry = load_dataset_registry(path, rebuild_if_missing=rebuild_if_missing)
    included = registry.loc[registry["status"] == "include", "dataset"].astype(str)
    return sorted(included.tolist())


def iter_processed_dataset_paths(
    processed_dir: Path = PROCESSED_ROOT,
    *,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    rebuild_registry: bool = True,
):
    for name in get_experiment_dataset_names(registry_path, rebuild_if_missing=rebuild_registry):
        x_path = processed_dir / f"{name}_X.csv"
        y_path = processed_dir / f"{name}_y.csv"
        if x_path.exists() and y_path.exists():
            yield name, x_path, y_path


def common_numeric_feature_names(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    min_features: int = 3,
) -> list[str]:
    left_cols = {
        col
        for col in left.columns
        if pd.api.types.is_numeric_dtype(left[col])
    }
    right_cols = {
        col
        for col in right.columns
        if pd.api.types.is_numeric_dtype(right[col])
    }
    common = sorted(left_cols & right_cols)
    if len(common) < min_features:
        return []
    return common
