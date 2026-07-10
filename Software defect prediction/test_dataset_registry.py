from pathlib import Path
import shutil

import pandas as pd

from utils.data_utils import standardize_label
from utils.dataset_registry import profile_cleaned_dataset, sanitize_feature_frame


raw = pd.DataFrame(
    {
        "id": [1, 2, 3, 4],
        "name": ["a", "b", "c", "d"],
        "metric": [0.1, 0.4, 0.2, 0.8],
        "metric_dup": [0.1, 0.4, 0.2, 0.8],
        "constant_col": [5, 5, 5, 5],
        "bug_count": [0, 2, 0, 1],
    }
)

standardized = standardize_label(raw)
assert standardized["label"].tolist() == [0, 1, 0, 1]

X_clean, removed = sanitize_feature_frame(standardized.drop(columns=["label"]))
assert list(X_clean.columns) == ["metric"]
assert "id" in removed["ignored_name_columns"]
assert "name" in removed["ignored_name_columns"]
assert "constant_col" in removed["constant_columns"]
assert "metric_dup" in removed["duplicate_columns"]

tmp_path = Path(__file__).resolve().parent / "_tmp_dataset_registry"
if tmp_path.exists():
    shutil.rmtree(tmp_path)
tmp_path.mkdir(parents=True, exist_ok=True)

valid_path = tmp_path / "demo.csv"
standardized.to_csv(valid_path, index=False)
prof = profile_cleaned_dataset(valid_path, curated_names={"demo"})
assert prof["status"] == "include"
assert prof["clean_feature_count"] == 1
assert prof["defects"] == 2

fake_path = tmp_path / "sample_submission.csv"
pd.DataFrame({"prediction": [0.1, 0.9]}).to_csv(fake_path, index=False)
fake_prof = profile_cleaned_dataset(fake_path, curated_names={"sample_submission"})
assert fake_prof["status"] == "exclude"

shutil.rmtree(tmp_path)

print("Dataset registry validation tests passed.")
