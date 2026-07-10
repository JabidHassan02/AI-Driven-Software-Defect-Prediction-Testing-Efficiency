from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


# ---------------------------------------------------------------------------
# NB06 helper
# ---------------------------------------------------------------------------

def test_ensemble_significance(
    baseline_folds_df: pd.DataFrame,
    ensemble_folds_df: pd.DataFrame,
    tab_dir: Path,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Run Wilcoxon signed-rank tests comparing ensemble vs baseline folds.
    """

    tab_dir = Path(tab_dir)
    tab_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------
    # Copy DataFrames
    # -------------------------------------------------------------------

    bdf = baseline_folds_df.copy()
    edf = ensemble_folds_df.copy()

    # -------------------------------------------------------------------
    # Normalize column names
    # -------------------------------------------------------------------

    bdf.columns = [str(c).strip().lower() for c in bdf.columns]
    edf.columns = [str(c).strip().lower() for c in edf.columns]

    # -------------------------------------------------------------------
    # Remove duplicate columns
    # -------------------------------------------------------------------

    bdf = bdf.loc[:, ~bdf.columns.duplicated()]
    edf = edf.loc[:, ~edf.columns.duplicated()]

    # -------------------------------------------------------------------
    # Debug print
    # -------------------------------------------------------------------

    print("\nBaseline Columns:")
    print(bdf.columns.tolist())

    print("\nEnsemble Columns:")
    print(edf.columns.tolist())

    # -------------------------------------------------------------------
    # Select Voting Ensemble rows if model column exists
    # -------------------------------------------------------------------

    if "model" in edf.columns:

        # Force Series conversion
        model_series = pd.Series(edf["model"]).astype(str)

        ve = edf[
            model_series.str.lower().str.contains(
                "voting|ensemble",
                na=False
            )
        ]

        if not ve.empty:
            edf = ve

    # -------------------------------------------------------------------
    # Pick best baseline per dataset/fold
    # -------------------------------------------------------------------

    if (
        "auc" in bdf.columns
        and "model" in bdf.columns
        and "technique" in bdf.columns
    ):

        bdf = (
            bdf.sort_values("auc", ascending=False)
            .groupby(["dataset", "fold"], as_index=False)
            .first()
        )

    # -------------------------------------------------------------------
    # Ensure fold column exists
    # -------------------------------------------------------------------

    if "fold" not in edf.columns:

        edf = edf.copy()

        edf["fold"] = (
            edf.groupby("dataset")
            .cumcount() + 1
        )

    # -------------------------------------------------------------------
    # Run significance tests
    # -------------------------------------------------------------------

    results = []

    datasets = pd.Series(edf["dataset"]).unique()

    for ds in datasets:

        e_ds = (
            edf[edf["dataset"] == ds]
            .sort_values("fold")
            .reset_index(drop=True)
        )

        b_ds = (
            bdf[bdf["dataset"] == ds]
            .sort_values("fold")
            .reset_index(drop=True)
        )

        metric_configs = [
            ("F1", "ensemble_f1", "f1"),
            ("AUC", "ensemble_auc", "auc"),
        ]

        for metric, e_col, b_col in metric_configs:

            # Fallback if ensemble columns are plain f1/auc
            if e_col not in e_ds.columns:

                fallback = metric.lower()

                if fallback in e_ds.columns:
                    e_col = fallback
                else:
                    continue

            if b_col not in b_ds.columns:
                continue

            e_vals = (
                pd.Series(e_ds[e_col])
                .dropna()
                .astype(float)
                .values
            )

            b_vals = (
                pd.Series(b_ds[b_col])
                .dropna()
                .astype(float)
                .values
            )

            n = min(len(e_vals), len(b_vals))

            if n < 2:
                p_value = np.nan

            else:

                diff = e_vals[:n] - b_vals[:n]

                if np.all(diff == 0):

                    p_value = 1.0

                else:

                    try:

                        _, p_value = wilcoxon(
                            e_vals[:n],
                            b_vals[:n]
                        )

                    except Exception as exc:

                        print(f"Wilcoxon failed for {ds} {metric}: {exc}")

                        p_value = np.nan

            e_mean = (
                float(np.mean(e_vals))
                if len(e_vals) > 0
                else np.nan
            )

            b_mean = (
                float(np.mean(b_vals[:n]))
                if n > 0
                else np.nan
            )

            results.append({

                "dataset": ds,
                "metric": metric,

                "ensemble_mean": round(e_mean, 4),

                "baseline_mean": round(b_mean, 4),

                "delta": round(
                    e_mean - b_mean,
                    4
                ) if not np.isnan(e_mean + b_mean)
                else np.nan,

                "p_value": round(
                    p_value,
                    4
                ) if not np.isnan(p_value)
                else np.nan,

                "significant": bool(
                    p_value < alpha
                ) if not np.isnan(p_value)
                else False,
            })

    # -------------------------------------------------------------------
    # Create results DataFrame
    # -------------------------------------------------------------------

    results_df = pd.DataFrame(results)

    # -------------------------------------------------------------------
    # Save CSV
    # -------------------------------------------------------------------

    out_path = tab_dir / "table_ensemble_significance.csv"

    results_df.to_csv(out_path, index=False)

    # -------------------------------------------------------------------
    # Print results
    # -------------------------------------------------------------------

    print("\nSignificance results saved to:")
    print(out_path)

    print("\nResults:\n")

    print(results_df.to_string(index=False))

    sig_count = results_df["significant"].sum()

    print(
        f"\nSignificant comparisons "
        f"(p < {alpha}): "
        f"{sig_count}/{len(results_df)}"
    )

    return results_df
# ---------------------------------------------------------------------------
# NB07 helper
# ---------------------------------------------------------------------------

def compare_cpdp_vs_wpdp(
    wpdp_results: pd.DataFrame,
    cpdp_results: pd.DataFrame,
    tab_dir: Path,
    fig_dir: Path,
) -> pd.DataFrame:

    """
    Compare WPDP vs CPDP performance.
    """

    import matplotlib.pyplot as plt

    # ---------------------------------------------------------
    # Create directories
    # ---------------------------------------------------------

    tab_dir = Path(tab_dir)
    fig_dir = Path(fig_dir)

    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # Copy data
    # ---------------------------------------------------------

    wpdp = wpdp_results.copy()
    cpdp = cpdp_results.copy()

    # ---------------------------------------------------------
    # Normalize columns
    # ---------------------------------------------------------

    wpdp.columns = [
        str(c).strip().lower()
        for c in wpdp.columns
    ]

    cpdp.columns = [
        str(c).strip().lower()
        for c in cpdp.columns
    ]

    # ---------------------------------------------------------
    # Remove duplicate columns
    # ---------------------------------------------------------

    wpdp = wpdp.loc[:, ~wpdp.columns.duplicated()]
    cpdp = cpdp.loc[:, ~cpdp.columns.duplicated()]

    # ---------------------------------------------------------
    # Rename CPDP target column
    # ---------------------------------------------------------

    if "target" in cpdp.columns:

        cpdp.rename(
            columns={
                "target": "dataset"
            },
            inplace=True
        )

    # ---------------------------------------------------------
    # Validate columns
    # ---------------------------------------------------------

    required_wpdp = [
        "dataset",
        "f1",
        "auc"
    ]

    required_cpdp = [
        "dataset",
        "f1",
        "auc"
    ]

    for col in required_wpdp:

        if col not in wpdp.columns:

            raise ValueError(
                f"Missing WPDP column: {col}"
            )

    for col in required_cpdp:

        if col not in cpdp.columns:

            raise ValueError(
                f"Missing CPDP column: {col}"
            )

    # ---------------------------------------------------------
    # Aggregate results
    # ---------------------------------------------------------

    wpdp_summary = (
        wpdp
        .groupby("dataset")[["f1", "auc"]]
        .mean()
        .reset_index()
    )

    cpdp_summary = (
        cpdp
        .groupby("dataset")[["f1", "auc"]]
        .mean()
        .reset_index()
    )

    # ---------------------------------------------------------
    # Merge results
    # ---------------------------------------------------------

    comparison = pd.merge(
        wpdp_summary,
        cpdp_summary,
        on="dataset",
        suffixes=(
            "_wpdp",
            "_cpdp"
        )
    )

    # ---------------------------------------------------------
    # Compute gaps
    # ---------------------------------------------------------

    comparison["f1_gap"] = (
        comparison["f1_wpdp"]
        - comparison["f1_cpdp"]
    )

    comparison["auc_gap"] = (
        comparison["auc_wpdp"]
        - comparison["auc_cpdp"]
    )

    # ---------------------------------------------------------
    # Save table
    # ---------------------------------------------------------

    out_csv = (
        tab_dir
        / "table_cpdp_vs_wpdp.csv"
    )

    comparison.to_csv(
        out_csv,
        index=False
    )

    print(
        f"\nComparison table saved to:\n{out_csv}"
    )

    # ---------------------------------------------------------
    # Plot comparison figure
    # ---------------------------------------------------------

    plt.figure(figsize=(12, 5))

    x = np.arange(len(comparison))

    plt.bar(
        x - 0.2,
        comparison["f1_wpdp"],
        width=0.4,
        label="WPDP"
    )

    plt.bar(
        x + 0.2,
        comparison["f1_cpdp"],
        width=0.4,
        label="CPDP"
    )

    plt.xticks(
        x,
        comparison["dataset"],
        rotation=45
    )

    plt.ylabel("F1 Score")

    plt.title(
        "WPDP vs CPDP Performance Comparison"
    )

    plt.legend()

    plt.tight_layout()

    fig_path = (
        fig_dir
        / "cpdp_vs_wpdp.png"
    )

    plt.savefig(
        fig_path,
        dpi=200
    )

    plt.close()

    print(
        f"Figure saved to:\n{fig_path}"
    )

    return comparison
# ---------------------------------------------------------------------------
# NB08 helper
# ---------------------------------------------------------------------------

def diagnose_negative_popt(
    results_df: pd.DataFrame,
    cleaned_dir: Path,
    tab_dir: Path,
    fig_dir: Path,
) -> dict:

    """
    Analyze datasets with negative P-opt values.
    """

    import matplotlib.pyplot as plt

    # ---------------------------------------------------------
    # Create directories
    # ---------------------------------------------------------

    tab_dir = Path(tab_dir)
    fig_dir = Path(fig_dir)

    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # Copy DataFrame
    # ---------------------------------------------------------

    df = results_df.copy()

    # ---------------------------------------------------------
    # Normalize columns
    # ---------------------------------------------------------

    df.columns = [
        str(c).strip().lower()
        for c in df.columns
    ]

    # ---------------------------------------------------------
    # Validate required columns
    # ---------------------------------------------------------

    required_cols = [
        "p_opt"
    ]

    for col in required_cols:

        if col not in df.columns:

            raise ValueError(
                f"Missing required column: {col}"
            )

    # ---------------------------------------------------------
    # Detect dataset column automatically
    # ---------------------------------------------------------

    dataset_col = None

    for candidate in [
        "target_dataset",
        "dataset",
        "project"
    ]:

        if candidate in df.columns:
            dataset_col = candidate
            break

    if dataset_col is None:

        raise ValueError(
            "No dataset column found."
        )

    # ---------------------------------------------------------
    # Identify negative P-opt datasets
    # ---------------------------------------------------------

    negative_df = df[
        df["p_opt"] < 0
    ].copy()

    negative_datasets = (
        negative_df[dataset_col]
        .astype(str)
        .unique()
        .tolist()
    )

    # ---------------------------------------------------------
    # Save CSV
    # ---------------------------------------------------------

    out_csv = (
        tab_dir
        / "negative_popt_analysis.csv"
    )

    negative_df.to_csv(
        out_csv,
        index=False
    )

    print(
        f"\nNegative P-opt analysis saved to:\n{out_csv}"
    )

    # ---------------------------------------------------------
    # Plot histogram
    # ---------------------------------------------------------

    plt.figure(figsize=(8, 5))

    plt.hist(
        df["p_opt"].dropna(),
        bins=20
    )

    plt.axvline(
        0,
        linestyle="--"
    )

    plt.xlabel("P-opt")

    plt.ylabel("Frequency")

    plt.title(
        "Distribution of P-opt Scores"
    )

    plt.tight_layout()

    fig_path = (
        fig_dir
        / "popt_distribution.png"
    )

    plt.savefig(
        fig_path,
        dpi=200
    )

    plt.close()

    print(
        f"Figure saved to:\n{fig_path}"
    )

    # ---------------------------------------------------------
    # Return summary
    # ---------------------------------------------------------

    return {

        "negative_datasets": negative_datasets,

        "num_negative": len(
            negative_datasets
        ),

        "output_csv": str(out_csv),

        "figure_path": str(fig_path),
    }

def analyze_resampling_effectiveness(
    valid_datasets,
    proc_dir,
    cleaned_dir,
    tab_dir,
    fig_dir,
):

    from pathlib import Path
    import pandas as pd

    proc_dir = Path(proc_dir)
    cleaned_dir = Path(cleaned_dir)
    tab_dir = Path(tab_dir)
    fig_dir = Path(fig_dir)

    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for ds in valid_datasets:

        try:

            x_file = proc_dir / f"{ds}_X.csv"

            if not x_file.exists():

                print(f"Missing file: {x_file}")

                continue

            df = pd.read_csv(x_file)

            results.append({

                "dataset": ds,

                "rows_after_processing": len(df),

                "columns": len(df.columns),

            })

        except Exception as e:

            print(f"Failed for {ds}: {e}")

    results_df = pd.DataFrame(results)

    out_csv = tab_dir / "smote_effectiveness.csv"

    results_df.to_csv(out_csv, index=False)

    print(f"\nSaved results to:\n{out_csv}")

    return results_df