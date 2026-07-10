from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from utils.dataset_registry import iter_processed_dataset_paths
from utils.model_utils import run_cv


RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parent
PROC_DIR = PROJECT_ROOT / "datasets" / "processed"
TAB_DIR = PROJECT_ROOT / "results" / "tables"
REGISTRY_PATH = TAB_DIR / "dataset_registry.csv"

TAB_DIR.mkdir(parents=True, exist_ok=True)


try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:
    XGBClassifier = None
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except Exception:
    LGBMClassifier = None
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier

    HAS_CATBOOST = True
except Exception:
    CatBoostClassifier = None
    HAS_CATBOOST = False

try:
    from sklearn.neural_network import MLPClassifier

    HAS_MLP = True
except Exception:
    MLPClassifier = None
    HAS_MLP = False


@dataclass(frozen=True)
class Candidate:
    model: str
    technique: str
    model_factory: Callable[[], object]
    resampler_factory: Callable[[], object] | None = None
    scaler_factory: Callable[[], object] | None = None

    @property
    def model_tech(self) -> str:
        return f"{self.model}_{self.technique}"


def make_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=60,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def make_extra_trees() -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=60,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def make_brf() -> BalancedRandomForestClassifier:
    return BalancedRandomForestClassifier(
        n_estimators=60,
        min_samples_leaf=2,
        sampling_strategy="auto",
        replacement=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def make_lr() -> LogisticRegression:
    return LogisticRegression(
        C=0.5,
        class_weight="balanced",
        solver="liblinear",
        max_iter=2000,
        random_state=RANDOM_STATE,
    )


def make_xgb(scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=150,
        learning_rate=0.04,
        max_depth=4,
        min_child_weight=3,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def make_lgbm(scale_pos_weight: float) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=5,
        num_leaves=31,
        min_child_samples=10,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )


def make_catboost(class_weights: dict) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=200,
        learning_rate=0.05,
        depth=5,
        l2_leaf_reg=3.0,
        class_weights=class_weights,
        random_seed=RANDOM_STATE,
        verbose=0,
        allow_writing_files=False,
    )


def make_mlp() -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=RANDOM_STATE,
    )


def make_smote(k_neighbors: int) -> SMOTE:
    return SMOTE(k_neighbors=k_neighbors, random_state=RANDOM_STATE)


def make_smoteenn(k_neighbors: int) -> SMOTEENN:
    return SMOTEENN(
        smote=SMOTE(k_neighbors=k_neighbors, random_state=RANDOM_STATE),
        random_state=RANDOM_STATE,
    )


def candidate_pipelines(y: pd.Series) -> list[Candidate]:
    minority = int((y == 1).sum())
    majority = int((y == 0).sum())
    spw = max(majority / max(minority, 1), 1.0)
    class_wt = {0: 1.0, 1: spw}

    candidates: list[Candidate] = [
        Candidate("BRF", "none", make_brf),
        Candidate("RF", "class_weight", make_rf),
        Candidate("ET", "class_weight", make_extra_trees),
    ]

    # --- SOTA gradient-boosting models (graceful degradation) ---
    if HAS_XGB:
        candidates.append(
            Candidate("XGB", "scale_pos_weight", lambda spw=spw: make_xgb(spw)),
        )
    else:
        print("  [skip] XGBoost not installed.", flush=True)

    if HAS_LGBM:
        candidates.append(
            Candidate("LGBM", "scale_pos_weight", lambda spw=spw: make_lgbm(spw)),
        )
    else:
        print("  [skip] LightGBM not installed.", flush=True)

    if HAS_CATBOOST:
        candidates.append(
            Candidate(
                "CatBoost",
                "class_weights",
                lambda cw=class_wt: make_catboost(cw),
            ),
        )
    else:
        print("  [skip] CatBoost not installed.", flush=True)

    # --- MLP deep-learning baseline (requires scaling) ---
    if HAS_MLP:
        candidates.append(
            Candidate("MLP", "early_stopping", make_mlp, scaler_factory=StandardScaler),
        )
    else:
        print("  [skip] MLPClassifier not available.", flush=True)

    # --- Resampling-based candidates (need enough minority samples) ---
    if minority >= 8:
        k = max(1, min(5, minority - 1))
        candidates.extend(
            [
                Candidate("RF", "SMOTE", make_rf, lambda k=k: make_smote(k)),
                Candidate(
                    "LR",
                    "SMOTEENN",
                    make_lr,
                    lambda k=k: make_smoteenn(k),
                    StandardScaler,
                ),
            ]
        )

    return candidates


def summarize_folds(
    dataset: str,
    candidate: Candidate,
    folds: pd.DataFrame,
    minority: int,
    defect_ratio: float,
) -> dict[str, object]:
    return {
        "Dataset": dataset,
        "Model": candidate.model,
        "Technique": candidate.technique,
        "Model_Tech": candidate.model_tech,
        "Folds": int(len(folds)),
        "Minority": minority,
        "Defect_Ratio": defect_ratio,
        "Accuracy": folds["accuracy"].mean(),
        "F1": folds["f1"].mean(),
        "Precision": folds["precision"].mean(),
        "Recall": folds["recall"].mean(),
        "AUC": folds["auc"].mean(),
        "PR_AUC": folds["pr_auc"].mean(),
        "MCC": folds["mcc"].mean(),
        "Threshold": folds["threshold"].mean(),
    }


def best_by_dataset(df: pd.DataFrame, metric: str = "F1") -> pd.DataFrame:
    if df.empty:
        return df
    ordered = df.sort_values(
        ["Dataset", metric, "PR_AUC", "AUC"],
        ascending=[True, False, False, False],
    )
    return ordered.groupby("Dataset", as_index=False).head(1).reset_index(drop=True)


def add_comparisons(adaptive: pd.DataFrame) -> pd.DataFrame:
    comparison = adaptive.copy()

    baseline_path = TAB_DIR / "table1_wpdp_baseline.csv"
    if baseline_path.exists():
        baseline = pd.read_csv(baseline_path)
        baseline_best = baseline.rename(
            columns={"AUC": "Baseline_AUC", "F1": "Baseline_F1"}
        ).sort_values(
            ["Dataset", "Baseline_F1", "PR_AUC", "Baseline_AUC"],
            ascending=[True, False, False, False],
        )
        baseline_best = (
            baseline_best.groupby("Dataset", as_index=False)
            .head(1)
            .reset_index(drop=True)
        )
        baseline_best = baseline_best[
            ["Dataset", "Model_Tech", "Baseline_F1", "Baseline_AUC"]
        ].rename(columns={"Model_Tech": "Best_Baseline"})
        comparison = comparison.merge(baseline_best, on="Dataset", how="left")
        comparison["Delta_F1_vs_Best_Baseline"] = (
            comparison["F1"] - comparison["Baseline_F1"]
        )
        comparison["Delta_AUC_vs_Best_Baseline"] = (
            comparison["AUC"] - comparison["Baseline_AUC"]
        )

    improved_path = TAB_DIR / "table_improved_FINAL.csv"
    if improved_path.exists():
        old = pd.read_csv(improved_path).rename(
            columns={"F1": "Old_Improved_F1", "ROC_AUC": "Old_Improved_AUC"}
        )
        old = old[["Dataset", "Old_Improved_F1", "Old_Improved_AUC"]]
        comparison = comparison.merge(old, on="Dataset", how="left")
        comparison["Delta_F1_vs_Old_Improved"] = (
            comparison["F1"] - comparison["Old_Improved_F1"]
        )
        comparison["Delta_AUC_vs_Old_Improved"] = (
            comparison["AUC"] - comparison["Old_Improved_AUC"]
        )

    return comparison


def write_outputs(
    summaries: list[dict[str, object]],
    folds: list[pd.DataFrame],
) -> pd.DataFrame:
    candidates = pd.DataFrame(summaries)
    folds_out = pd.concat(folds, ignore_index=True) if folds else pd.DataFrame()
    selected = best_by_dataset(candidates, metric="F1")
    comparison = add_comparisons(selected)

    candidates.to_csv(TAB_DIR / "table_adaptive_improved_candidates.csv", index=False)
    selected.to_csv(TAB_DIR / "table_adaptive_improved.csv", index=False)
    folds_out.to_csv(TAB_DIR / "table_adaptive_improved_folds.csv", index=False)
    comparison.to_csv(TAB_DIR / "table_adaptive_vs_baseline.csv", index=False)
    return comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate adaptive model candidates for each processed dataset."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore existing adaptive-result CSVs and recompute every dataset.",
    )
    return parser.parse_args()


def main(force: bool = False) -> None:
    candidates_path = TAB_DIR / "table_adaptive_improved_candidates.csv"
    folds_path = TAB_DIR / "table_adaptive_improved_folds.csv"
    selected_path = TAB_DIR / "table_adaptive_improved.csv"

    if force:
        all_summaries = []
        completed = set()
        print("Fresh run requested: ignoring existing adaptive-result CSVs.", flush=True)
    elif candidates_path.exists() and selected_path.exists():
        existing_candidates = pd.read_csv(candidates_path)
        all_summaries: list[dict[str, object]] = existing_candidates.to_dict("records")
        completed = set(pd.read_csv(selected_path)["Dataset"].astype(str))
        print(f"Resuming: {len(completed)} dataset(s) already complete.", flush=True)
    else:
        all_summaries = []
        completed = set()

    if folds_path.exists() and not force:
        existing_folds = pd.read_csv(folds_path)
        all_folds: list[pd.DataFrame] = [existing_folds]
    else:
        all_folds = []

    comparison = pd.DataFrame()

    for name, x_path, y_path in iter_processed_dataset_paths(
        PROC_DIR, registry_path=REGISTRY_PATH
    ):
        if name in completed:
            print(f"Skipping {name}: already complete.", flush=True)
            continue

        X = pd.read_csv(x_path)
        y = pd.read_csv(y_path).squeeze().astype(int)
        counts = y.value_counts()

        if len(counts) < 2 or int(counts.min()) < 2:
            print(f"Skipping {name}: not enough samples per class.", flush=True)
            continue

        minority = int((y == 1).sum())
        defect_ratio = float(y.mean())
        print(
            f"\n{name}: n={len(y)}, defects={minority}, ratio={defect_ratio:.3f}",
            flush=True,
        )

        for candidate in candidate_pipelines(y):
            try:
                folds = run_cv(
                    X,
                    y,
                    candidate.model_factory,
                    resampler_factory=candidate.resampler_factory,
                    scaler_factory=candidate.scaler_factory,
                    n_splits=5,
                    random_state=RANDOM_STATE,
                    threshold_tuning="train_cv",
                    threshold_metric="f1",
                    inner_threshold_splits=2,
                    allow_partial_folds=True,
                    raise_on_error=False,
                )
            except Exception as exc:
                print(f"  {candidate.model_tech:<18} failed: {exc}", flush=True)
                continue

            if folds.empty:
                print(f"  {candidate.model_tech:<18} no valid folds", flush=True)
                continue

            summary = summarize_folds(name, candidate, folds, minority, defect_ratio)
            all_summaries.append(summary)

            fold_df = folds.copy()
            fold_df["Dataset"] = name
            fold_df["Model"] = candidate.model
            fold_df["Technique"] = candidate.technique
            fold_df["Model_Tech"] = candidate.model_tech
            all_folds.append(fold_df)

            print(
                f"  {candidate.model_tech:<18} "
                f"F1={summary['F1']:.3f} "
                f"PR={summary['PR_AUC']:.3f} "
                f"AUC={summary['AUC']:.3f}",
                flush=True,
            )

        comparison = write_outputs(all_summaries, all_folds)
        print(f"  Progress saved after {name}.", flush=True)

    print("\nSaved:", flush=True)
    print(f"  {TAB_DIR / 'table_adaptive_improved_candidates.csv'}", flush=True)
    print(f"  {TAB_DIR / 'table_adaptive_improved.csv'}", flush=True)
    print(f"  {TAB_DIR / 'table_adaptive_improved_folds.csv'}", flush=True)
    print(f"  {TAB_DIR / 'table_adaptive_vs_baseline.csv'}", flush=True)

    comparison_path = TAB_DIR / "table_adaptive_vs_baseline.csv"
    if comparison.empty and comparison_path.exists() and not force:
        comparison = pd.read_csv(comparison_path)

    if not comparison.empty:
        print("\nAdaptive selected mean metrics:", flush=True)
        print(
            comparison[
                [
                    "F1",
                    "Precision",
                    "Recall",
                    "AUC",
                    "PR_AUC",
                    "Delta_F1_vs_Best_Baseline",
                    "Delta_F1_vs_Old_Improved",
                ]
            ]
            .mean(numeric_only=True)
            .round(4)
            .to_string()
        )


if __name__ == "__main__":
    main(force=parse_args().force)
