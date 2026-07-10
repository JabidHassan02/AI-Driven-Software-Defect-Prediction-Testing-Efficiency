from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "datasets" / "1-raw"
CLEANED_ROOT = PROJECT_ROOT / "datasets" / "2-cleaned"
RELIABLE_RAW_ROOT = DATA_ROOT / "01 - Reliable"

TRUE_LABEL_TOKENS = {"true", "t", "yes", "y", "1", "buggy", "defective", "positive"}
FALSE_LABEL_TOKENS = {"false", "f", "no", "n", "0", "clean", "negative"}
TABULAR_EXTENSIONS = (".csv", ".xlsx", ".xls")
DEFAULT_LABEL_CANDIDATES = (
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
)
LABEL_CONTEXT_BLACKLIST = {
    "commit",
    "warning",
    "security",
    "performance",
    "analysis",
    "submission",
}
SAFE_LABEL_REGEXES = (
    re.compile(r"^(?:num_|num)?(?:bug|bugs|defect|defects)$"),
    re.compile(r"^(?:bug|bugs|defect|defects|label|labels|class|faulty|target)_count$"),
    re.compile(r"^(?:count_|total_)?(?:bug|bugs|defect|defects)$"),
)


def _preferred_root(root: Path, curated_only: bool) -> Path:
    if curated_only and (root / "01 - Reliable").exists():
        return root / "01 - Reliable"
    return root


def _normalize_dataset_name(path: Path, root: Path) -> str:
    rel = path.relative_to(root).with_suffix("")
    return str(rel).replace("\\", "__").replace("/", "__").lower()


def _read_tabular(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported tabular format: {path.suffix}")


def load_csvs(
    root: Path = DATA_ROOT,
    *,
    curated_only: bool = True,
    extensions: Sequence[str] = TABULAR_EXTENSIONS,
) -> Dict[str, pd.DataFrame]:
    datasets: Dict[str, pd.DataFrame] = {}
    scan_root = _preferred_root(root, curated_only=curated_only)
    if not scan_root.exists():
        print(f"Warning: {scan_root} does not exist.")
        return datasets

    wanted_exts = {ext.lower() for ext in extensions}
    for path in sorted(scan_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in wanted_exts:
            continue

        name = _normalize_dataset_name(path, scan_root)
        if name in datasets:
            name = f"{name}__dup"

        try:
            datasets[name] = _read_tabular(path)
        except Exception as exc:
            print(f"Error loading {path}: {exc}")

    return datasets


def _looks_like_label_column(col_name: str, label_candidates: Iterable[str]) -> bool:
    lower_col = col_name.lower()
    if lower_col in {candidate.lower() for candidate in label_candidates}:
        return True

    if any(token in lower_col for token in LABEL_CONTEXT_BLACKLIST):
        return False

    return any(pattern.match(lower_col) for pattern in SAFE_LABEL_REGEXES)


def _find_label_column(df: pd.DataFrame, label_candidates: Iterable[str]) -> Optional[str]:
    normalized = {col.lower(): col for col in df.columns}
    for candidate in label_candidates:
        candidate_lower = candidate.lower()
        if candidate_lower in normalized:
            return normalized[candidate_lower]

    # Safe fallback: allow only explicit label-like patterns (e.g. "bug_count").
    for col in df.columns:
        if _looks_like_label_column(col, label_candidates):
            return col

    return None


def standardize_label(
    df: pd.DataFrame,
    label_candidates: Sequence[str] = DEFAULT_LABEL_CANDIDATES,
) -> pd.DataFrame:
    """
    Find the defect column and convert it to binary `label` (0/1),
    using the rule `label > 0 -> 1`, else `0`.
    """
    df = df.copy()
    found_col = _find_label_column(df, label_candidates)
    if found_col is None:
        raise ValueError(f"No label column found in {list(df.columns)}")

    y = df[found_col]

    if pd.api.types.is_numeric_dtype(y):
        y_bin = (pd.to_numeric(y, errors="coerce").fillna(0) > 0).astype(int)
    else:
        y_str = y.astype(str).str.strip().str.lower()

        y_num = pd.to_numeric(y_str, errors="coerce")
        y_bin = pd.Series(0, index=y.index, dtype=int)

        numeric_mask = y_num.notna()
        y_bin.loc[numeric_mask] = (y_num.loc[numeric_mask] > 0).astype(int)

        token_mask = ~numeric_mask
        y_bin.loc[token_mask] = y_str.loc[token_mask].isin(TRUE_LABEL_TOKENS).astype(int)

        # Explicitly set known false tokens for clarity.
        false_mask = y_str.isin(FALSE_LABEL_TOKENS)
        y_bin.loc[false_mask] = 0

    df["label"] = y_bin.astype(int)

    if found_col != "label":
        df.drop(columns=[found_col], inplace=True)

    return df


def save_cleaned(df: pd.DataFrame, name: str, out_dir: Path = CLEANED_ROOT):
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)
