from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from utils.model_utils import run_cv

PROJECT_ROOT = Path(__file__).resolve().parent
PROC_DIR = PROJECT_ROOT / "datasets" / "processed"
NAME = "ant-1.7"

X = pd.read_csv(PROC_DIR / f"{NAME}_X.csv")
y = pd.read_csv(PROC_DIR / f"{NAME}_y.csv").squeeze()


def make_rf():
    return RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced_subsample",
        n_jobs=1,
    )


print(f"Running real-data CV smoke test on '{NAME}'...")
results = run_cv(
    X,
    y,
    make_rf,
    n_splits=5,
    threshold_tuning="fixed",
    verbose=True,
)

assert not results.empty
print("Mean metrics:")
print(results[["f1", "auc", "mcc", "pr_auc"]].mean(numeric_only=True))
