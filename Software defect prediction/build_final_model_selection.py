from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
TAB_DIR = PROJECT_ROOT / "results" / "tables"

ADAPTIVE_CANDIDATES_PATH = TAB_DIR / "table_adaptive_improved_candidates.csv"
BASELINE_SUMMARY_PATH = TAB_DIR / "table1_wpdp_baseline.csv"
BASELINE_FOLDS_PATH = TAB_DIR / "table1_wpdp_baseline_folds.csv"
REGISTRY_PATH = TAB_DIR / "dataset_registry.csv"

CANDIDATES_OUT = TAB_DIR / "table_model_selection_candidates.csv"
FINAL_OUT = TAB_DIR / "table_model_selection_final.csv"
LEGACY_FINAL_OUT = TAB_DIR / "table_improved_FINAL.csv"


METRIC_COLUMNS = [
    "Accuracy",
    "F1",
    "Precision",
    "Recall",
    "AUC",
    "PR_AUC",
    "MCC",
    "Threshold",
]

# F1 is the primary selection metric for the final table. Secondary metrics remain
# in the output as deltas so any AUC/PR-AUC/MCC tradeoffs are visible.
SELECTION_FLOOR_METRICS = ("F1",)


def _load_registry_metrics() -> pd.DataFrame:
    if not REGISTRY_PATH.exists():
        return pd.DataFrame(columns=["Dataset", "Minority", "Defect_Ratio"])

    registry = pd.read_csv(REGISTRY_PATH)
    rename_map = {
        "dataset": "Dataset",
        "defects": "Minority",
        "defect_rate": "Defect_Ratio",
    }
    available = [col for col in rename_map if col in registry.columns]
    if not available:
        return pd.DataFrame(columns=["Dataset", "Minority", "Defect_Ratio"])

    registry = registry[available].rename(columns=rename_map)
    return registry


def _standardize_candidates(df: pd.DataFrame, source: str) -> pd.DataFrame:
    out = df.copy()

    if "Model_Tech" not in out.columns and {"Model", "Technique"}.issubset(out.columns):
        out["Model_Tech"] = out["Model"].astype(str) + "_" + out["Technique"].astype(str)

    for col in ["Dataset", "Model", "Technique", "Model_Tech"]:
        if col not in out.columns:
            out[col] = np.nan

    for col in METRIC_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan

    if "Folds" not in out.columns:
        out["Folds"] = np.nan
    if "Minority" not in out.columns:
        out["Minority"] = np.nan
    if "Defect_Ratio" not in out.columns:
        out["Defect_Ratio"] = np.nan

    out["Source"] = source
    return out[
        [
            "Dataset",
            "Model",
            "Technique",
            "Model_Tech",
            "Source",
            "Folds",
            "Minority",
            "Defect_Ratio",
            *METRIC_COLUMNS,
        ]
    ]


def _summarize_baseline_folds() -> pd.DataFrame:
    if not BASELINE_FOLDS_PATH.exists():
        return pd.DataFrame()

    folds = pd.read_csv(BASELINE_FOLDS_PATH)
    required = {"Dataset", "Model", "Technique", "Model_Tech"}
    if not required.issubset(folds.columns):
        return pd.DataFrame()

    agg_map = {
        "fold": "count",
        "precision": "mean",
        "recall": "mean",
        "threshold": "mean",
    }
    for metric in ["accuracy", "f1", "auc", "pr_auc", "mcc"]:
        if metric in folds.columns:
            agg_map[metric] = "mean"

    summary = (
        folds.groupby(["Dataset", "Model", "Technique", "Model_Tech"], as_index=False)
        .agg(agg_map)
        .rename(
            columns={
                "fold": "Folds",
                "precision": "Precision",
                "recall": "Recall",
                "threshold": "Threshold",
                "accuracy": "Accuracy_from_folds",
                "f1": "F1_from_folds",
                "auc": "AUC_from_folds",
                "pr_auc": "PR_AUC_from_folds",
                "mcc": "MCC_from_folds",
            }
        )
    )
    return summary


def _load_baseline_candidates() -> pd.DataFrame:
    if not BASELINE_SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Missing baseline summary: {BASELINE_SUMMARY_PATH}")

    baseline = pd.read_csv(BASELINE_SUMMARY_PATH)
    if "Model_Tech" not in baseline.columns and {"Model", "Technique"}.issubset(baseline.columns):
        baseline["Model_Tech"] = (
            baseline["Model"].astype(str) + "_" + baseline["Technique"].astype(str)
        )

    fold_summary = _summarize_baseline_folds()
    if not fold_summary.empty:
        baseline = baseline.merge(
            fold_summary,
            on=["Dataset", "Model", "Technique", "Model_Tech"],
            how="left",
        )

    for metric in ["Accuracy", "F1", "AUC", "PR_AUC", "MCC"]:
        folded = f"{metric}_from_folds"
        if metric not in baseline.columns and folded in baseline.columns:
            baseline[metric] = baseline[folded]

    baseline = baseline.merge(_load_registry_metrics(), on="Dataset", how="left")
    return _standardize_candidates(baseline, source="baseline")


def _load_adaptive_candidates() -> pd.DataFrame:
    if not ADAPTIVE_CANDIDATES_PATH.exists():
        raise FileNotFoundError(f"Missing adaptive candidates: {ADAPTIVE_CANDIDATES_PATH}")
    return _standardize_candidates(
        pd.read_csv(ADAPTIVE_CANDIDATES_PATH),
        source="adaptive",
    )


def _best_by_dataset(df: pd.DataFrame) -> pd.DataFrame:
    ordered = df.copy()
    ordered["_source_rank"] = ordered["Source"].map({"adaptive": 0, "baseline": 1}).fillna(2)
    ordered = ordered.sort_values(
        ["Dataset", "F1", "PR_AUC", "AUC", "_source_rank"],
        ascending=[True, False, False, False, True],
    )
    return (
        ordered.groupby("Dataset", as_index=False)
        .head(1)
        .drop(columns=["_source_rank"])
        .reset_index(drop=True)
    )


def _best_with_baseline_floor(
    candidates: pd.DataFrame,
    baseline: pd.DataFrame,
    floor_metrics: tuple[str, ...] = ("F1", "AUC", "PR_AUC", "MCC"),
) -> pd.DataFrame:
    baseline_best = _best_by_dataset(baseline)
    baseline_best = baseline_best[["Dataset", *floor_metrics]].rename(
        columns={metric: f"Baseline_{metric}" for metric in floor_metrics}
    )

    scored = candidates.merge(baseline_best, on="Dataset", how="left")
    keep = pd.Series(True, index=scored.index)
    for metric in floor_metrics:
        keep &= (
            scored[metric].fillna(-np.inf)
            >= scored[f"Baseline_{metric}"].fillna(-np.inf) - 1e-12
        )

    eligible = scored.loc[keep, candidates.columns]
    if eligible.empty:
        eligible = baseline

    return _best_by_dataset(eligible)


def _add_baseline_comparison(selected: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    baseline_best = _best_by_dataset(baseline)
    baseline_best = baseline_best[
        ["Dataset", "Model_Tech", "F1", "AUC", "PR_AUC", "MCC"]
    ].rename(
        columns={
            "Model_Tech": "Best_Baseline",
            "F1": "Baseline_F1",
            "AUC": "Baseline_AUC",
            "PR_AUC": "Baseline_PR_AUC",
            "MCC": "Baseline_MCC",
        }
    )

    comparison = selected.merge(baseline_best, on="Dataset", how="left")
    comparison["Delta_F1_vs_Best_Baseline"] = (
        comparison["F1"] - comparison["Baseline_F1"]
    )
    comparison["Delta_AUC_vs_Best_Baseline"] = (
        comparison["AUC"] - comparison["Baseline_AUC"]
    )
    comparison["Delta_PR_AUC_vs_Best_Baseline"] = (
        comparison["PR_AUC"] - comparison["Baseline_PR_AUC"]
    )
    comparison["Delta_MCC_vs_Best_Baseline"] = (
        comparison["MCC"] - comparison["Baseline_MCC"]
    )

    delta_cols = [col for col in comparison.columns if col.startswith("Delta_")]
    for col in delta_cols:
        comparison.loc[comparison[col].abs() < 1e-12, col] = 0.0

    comparison["Selection_Source"] = comparison["Source"]
    comparison["Resampler"] = comparison["Technique"]
    comparison["ROC_AUC"] = comparison["AUC"]
    comparison["Baseline_ROC_AUC"] = comparison["Baseline_AUC"]
    return comparison


def build_final_selection(project_root: Path | None = None) -> pd.DataFrame:
    if project_root is not None:
        global TAB_DIR
        global ADAPTIVE_CANDIDATES_PATH
        global BASELINE_SUMMARY_PATH
        global BASELINE_FOLDS_PATH
        global REGISTRY_PATH
        global CANDIDATES_OUT
        global FINAL_OUT
        global LEGACY_FINAL_OUT

        root = Path(project_root).resolve()
        TAB_DIR = root / "results" / "tables"
        ADAPTIVE_CANDIDATES_PATH = TAB_DIR / "table_adaptive_improved_candidates.csv"
        BASELINE_SUMMARY_PATH = TAB_DIR / "table1_wpdp_baseline.csv"
        BASELINE_FOLDS_PATH = TAB_DIR / "table1_wpdp_baseline_folds.csv"
        REGISTRY_PATH = TAB_DIR / "dataset_registry.csv"
        CANDIDATES_OUT = TAB_DIR / "table_model_selection_candidates.csv"
        FINAL_OUT = TAB_DIR / "table_model_selection_final.csv"
        LEGACY_FINAL_OUT = TAB_DIR / "table_improved_FINAL.csv"

    TAB_DIR.mkdir(parents=True, exist_ok=True)

    adaptive = _load_adaptive_candidates()
    baseline = _load_baseline_candidates()
    candidates = pd.concat([adaptive, baseline], ignore_index=True)
    selected = _best_with_baseline_floor(
        candidates,
        baseline,
        floor_metrics=SELECTION_FLOOR_METRICS,
    )
    final = _add_baseline_comparison(selected, baseline)

    candidates.to_csv(CANDIDATES_OUT, index=False)
    final.to_csv(FINAL_OUT, index=False)
    final.to_csv(LEGACY_FINAL_OUT, index=False)
    return final


def main() -> None:
    final = build_final_selection()
    delta_cols = [col for col in final.columns if col.startswith("Delta_")]
    print(f"Saved: {CANDIDATES_OUT}")
    print(f"Saved: {FINAL_OUT}")
    print(f"Saved: {LEGACY_FINAL_OUT}")
    print()
    print(
        "Selection policy: maximize F1 with no F1 drop versus the best baseline; "
        "secondary metric deltas are reported as tradeoffs."
    )
    print()
    print("Final model-selection macro metrics:")
    print(
        final[["Precision", "Recall", "F1", "ROC_AUC", "PR_AUC", "MCC"]]
        .mean(numeric_only=True)
        .round(4)
        .to_string()
    )
    print()
    print("Negative deltas vs best baseline:")
    print((final[delta_cols] < -1e-12).sum().astype(int).to_string())
    print()
    print("F1 selection counts:")
    delta_f1 = final["Delta_F1_vs_Best_Baseline"]
    print(f"Baseline-floor ties: {int((delta_f1.abs() <= 1e-12).sum())}")
    print(f"Positive F1 gains: {int((delta_f1 > 1e-12).sum())}")


if __name__ == "__main__":
    main()
