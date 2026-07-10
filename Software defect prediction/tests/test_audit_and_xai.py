"""
tests/test_audit_and_xai.py
Unit tests for the new audit utilities and SOTA model factories.

All tests are deterministic, require no internet, and run in < 10 seconds.
"""
from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path for imports
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RANDOM_STATE = 42


# ===========================================================================
# Shared helpers (reproduced from notebook 10 to keep tests self-contained)
# ===========================================================================

def md5_hash_rows(df: pd.DataFrame) -> list[str]:
    """Return a list of MD5 hex-digests, one per row."""
    hashes = []
    for _, row in df.iterrows():
        row_bytes = row.to_string().encode("utf-8")
        hashes.append(hashlib.md5(row_bytes).hexdigest())
    return hashes


def audit_hash_overlap(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 3,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Check train/test row overlap across all CV folds via MD5 hashing."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    records = []
    combined = X.copy()
    combined["__label__"] = y.values

    for fold_id, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        train_hashes = set(md5_hash_rows(combined.iloc[train_idx]))
        test_hashes = set(md5_hash_rows(combined.iloc[test_idx]))
        overlap = train_hashes & test_hashes

        records.append({
            "fold": fold_id,
            "train_rows": len(train_idx),
            "test_rows": len(test_idx),
            "overlap_count": len(overlap),
            "overlap_ratio_pct": round(100.0 * len(overlap) / max(len(test_idx), 1), 4),
        })

    return pd.DataFrame(records)


def mini_permutation_test(
    X: pd.DataFrame,
    y: pd.Series,
    n_permutations: int = 3,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Lightweight permutation test returning real vs shuffled F1."""
    from sklearn.impute import SimpleImputer

    imputer = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    min_class = int(y.value_counts().min())
    n_splits = min(3, max(2, min_class))

    def _cv_f1(X_data, y_data, seed):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        fold_f1s = []
        for train_idx, test_idx in skf.split(X_data, y_data):
            clf = RandomForestClassifier(
                n_estimators=10, max_features="sqrt",
                class_weight="balanced", random_state=seed, n_jobs=1,
            )
            clf.fit(X_data.iloc[train_idx], y_data.iloc[train_idx])
            preds = clf.predict(X_data.iloc[test_idx])
            fold_f1s.append(f1_score(y_data.iloc[test_idx], preds, zero_division=0))
        return float(np.mean(fold_f1s))

    real_f1 = _cv_f1(X_imp, y, random_state)
    rng = np.random.RandomState(random_state)
    shuffled_f1s = []
    for i in range(n_permutations):
        y_shuffled = y.sample(frac=1, random_state=rng.randint(0, 2**31)).reset_index(drop=True)
        try:
            sf = _cv_f1(X_imp, y_shuffled, random_state + i + 1)
        except Exception:
            sf = 0.0
        shuffled_f1s.append(sf)

    return pd.DataFrame({
        "metric": ["real_f1", "shuffled_mean_f1", "shuffled_std_f1", "delta"],
        "value": [
            round(real_f1, 4),
            round(float(np.mean(shuffled_f1s)), 4),
            round(float(np.std(shuffled_f1s)), 4),
            round(real_f1 - float(np.mean(shuffled_f1s)), 4),
        ],
    })


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture
def synthetic_dataset():
    """Create a small synthetic binary classification dataset."""
    X_arr, y_arr = make_classification(
        n_samples=120,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        n_classes=2,
        weights=[0.7, 0.3],
        random_state=RANDOM_STATE,
    )
    X = pd.DataFrame(X_arr, columns=[f"feat_{i}" for i in range(10)])
    y = pd.Series(y_arr, name="label")
    return X, y


@pytest.fixture
def dataset_with_duplicates():
    """Create a dataset that has exact duplicate rows."""
    base = pd.DataFrame({
        "a": [1, 2, 3, 4, 5],
        "b": [10, 20, 30, 40, 50],
    })
    # Rows 0,1,2 are in "train"; row 0 is duplicated in "test"
    train = base.iloc[[0, 1, 2]]
    test = base.iloc[[0, 3, 4]]  # row 0 overlaps
    return train, test


# ===========================================================================
# Test 1: Row hashing correctly detects overlaps
# ===========================================================================

class TestHashOverlap:
    def test_no_overlap_on_clean_split(self, synthetic_dataset):
        """StratifiedKFold must produce zero train/test overlap."""
        X, y = synthetic_dataset
        result = audit_hash_overlap(X, y, n_splits=3)

        assert "overlap_count" in result.columns
        assert result["overlap_count"].sum() == 0
        assert (result["overlap_ratio_pct"] == 0.0).all()

    def test_detects_known_overlap(self, dataset_with_duplicates):
        """md5_hash_rows must correctly identify matching rows."""
        train, test = dataset_with_duplicates

        train_hashes = set(md5_hash_rows(train))
        test_hashes = set(md5_hash_rows(test))
        overlap = train_hashes & test_hashes

        # Row 0 is the same in both, so overlap must be exactly 1
        assert len(overlap) == 1

    def test_hash_deterministic(self):
        """Same data must produce same hashes on repeated calls."""
        df = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
        h1 = md5_hash_rows(df)
        h2 = md5_hash_rows(df)
        assert h1 == h2


# ===========================================================================
# Test 2: Permutation test outputs correct structure
# ===========================================================================

class TestPermutationTest:
    def test_output_structure(self, synthetic_dataset):
        """Permutation test must return the expected columns and rows."""
        X, y = synthetic_dataset
        result = mini_permutation_test(X, y, n_permutations=2)

        assert len(result) == 4
        expected_metrics = {"real_f1", "shuffled_mean_f1", "shuffled_std_f1", "delta"}
        assert set(result["metric"]) == expected_metrics

    def test_real_f1_higher_than_shuffled(self, synthetic_dataset):
        """On informative features, real F1 should exceed shuffled F1."""
        X, y = synthetic_dataset
        result = mini_permutation_test(X, y, n_permutations=3)

        values = dict(zip(result["metric"], result["value"]))
        # Real F1 should be meaningfully above shuffled
        assert values["real_f1"] > values["shuffled_mean_f1"]
        assert values["delta"] > 0

    def test_shuffled_variance_is_numeric(self, synthetic_dataset):
        """Standard deviation must be a finite non-negative number."""
        X, y = synthetic_dataset
        result = mini_permutation_test(X, y, n_permutations=3)
        std_val = float(result.loc[result["metric"] == "shuffled_std_f1", "value"].iloc[0])
        assert np.isfinite(std_val)
        assert std_val >= 0.0


# ===========================================================================
# Test 3: SOTA model factories — graceful instantiation or degradation
# ===========================================================================

class TestModelFactories:
    def test_xgboost_factory(self):
        """XGBClassifier must instantiate or degrade without crashing."""
        try:
            from xgboost import XGBClassifier
            clf = XGBClassifier(
                n_estimators=10, random_state=RANDOM_STATE,
                eval_metric="logloss", n_jobs=1,
            )
            assert hasattr(clf, "fit")
            assert hasattr(clf, "predict")
        except ImportError:
            pytest.skip("XGBoost not installed — graceful skip.")

    def test_lightgbm_factory(self):
        """LGBMClassifier must instantiate or degrade without crashing."""
        try:
            from lightgbm import LGBMClassifier
            clf = LGBMClassifier(
                n_estimators=10, random_state=RANDOM_STATE,
                verbose=-1, n_jobs=1,
            )
            assert hasattr(clf, "fit")
            assert hasattr(clf, "predict")
        except ImportError:
            pytest.skip("LightGBM not installed — graceful skip.")

    def test_catboost_factory(self):
        """CatBoostClassifier must instantiate or degrade without crashing."""
        try:
            from catboost import CatBoostClassifier
            clf = CatBoostClassifier(
                iterations=10, random_seed=RANDOM_STATE,
                verbose=0, allow_writing_files=False,
            )
            assert hasattr(clf, "fit")
            assert hasattr(clf, "predict")
        except ImportError:
            pytest.skip("CatBoost not installed — graceful skip.")

    def test_mlp_factory(self):
        """MLPClassifier must always be available from sklearn."""
        from sklearn.neural_network import MLPClassifier
        clf = MLPClassifier(
            hidden_layer_sizes=(16,), max_iter=10, random_state=RANDOM_STATE,
        )
        assert hasattr(clf, "fit")
        assert hasattr(clf, "predict")

    def test_candidate_pipelines_never_crashes(self, synthetic_dataset):
        """candidate_pipelines must return a non-empty list regardless of installed libs."""
        # Import the actual candidate_pipelines from the project
        try:
            from run_adaptive_model_selection import candidate_pipelines
        except ImportError:
            pytest.skip("run_adaptive_model_selection not importable from this path.")

        _, y = synthetic_dataset
        candidates = candidate_pipelines(y)
        assert isinstance(candidates, list)
        assert len(candidates) >= 3  # at least BRF, RF, ET are always present

    def test_all_factories_produce_sklearn_compatible(self, synthetic_dataset):
        """Every returned candidate must have a model_factory that produces fit/predict."""
        try:
            from run_adaptive_model_selection import candidate_pipelines
        except ImportError:
            pytest.skip("run_adaptive_model_selection not importable.")

        _, y = synthetic_dataset
        candidates = candidate_pipelines(y)
        for candidate in candidates:
            model = candidate.model_factory()
            assert hasattr(model, "fit"), f"{candidate.model} factory has no fit()"
            assert hasattr(model, "predict"), f"{candidate.model} factory has no predict()"
