from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def get_loc_column(
    df: pd.DataFrame,
    candidates: Optional[list[str]] = None,
) -> Optional[str]:
    if candidates is None:
        candidates = [
            "loc",
            "lines",
            "code",
            "wmc",
            "volume",
            "size",
            "loc_total",
            "loc_blank",
            "branch_count",
        ]

    normalized = {candidate.lower() for candidate in candidates}
    for col in df.columns:
        if col.lower() in normalized:
            return col
    return None


def _prepare_effort_frame(
    df: pd.DataFrame,
    *,
    label_col: str,
    prob_col: str,
    cost_col: str,
) -> pd.DataFrame:
    missing = [col for col in (label_col, prob_col, cost_col) if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for effort metrics: {missing}")

    out = df[[label_col, prob_col, cost_col]].copy()
    out[label_col] = pd.to_numeric(out[label_col], errors="coerce").fillna(0).astype(int)
    out[prob_col] = pd.to_numeric(out[prob_col], errors="coerce").fillna(0.0).astype(float)
    out[cost_col] = pd.to_numeric(out[cost_col], errors="coerce").fillna(0.0).astype(float)
    out[cost_col] = out[cost_col].clip(lower=1e-12)
    return out


def _cost_effectiveness_auc(
    df_sorted: pd.DataFrame,
    *,
    label_col: str,
    cost_col: str,
) -> float:
    total_cost = float(df_sorted[cost_col].sum())
    total_defects = float(df_sorted[label_col].sum())
    if total_cost <= 0 or total_defects <= 0:
        return 0.0

    cum_cost = np.concatenate(([0.0], df_sorted[cost_col].cumsum().to_numpy() / total_cost))
    cum_defect = np.concatenate(
        ([0.0], df_sorted[label_col].cumsum().to_numpy(dtype=float) / total_defects)
    )
    return float(np.trapezoid(cum_defect, cum_cost))


def calculate_p_opt(
    df: pd.DataFrame,
    *,
    label_col: str = "label",
    prob_col: str = "prob",
    cost_col: str = "cost",
    random_auc: float = 0.5,
    return_details: bool = False,
):
    frame = _prepare_effort_frame(df, label_col=label_col, prob_col=prob_col, cost_col=cost_col)

    if frame[label_col].sum() <= 0:
        model_sorted = frame.sort_values(by=prob_col, ascending=False, kind="mergesort")
        if return_details:
            details = {"auc_model": 0.0, "auc_optimal": 0.0, "auc_random": float(random_auc)}
            return 0.0, model_sorted, details
        return 0.0, model_sorted

    optimal_sorted = frame.sort_values(
        by=[label_col, cost_col],
        ascending=[False, True],
        kind="mergesort",
    )
    model_sorted = frame.sort_values(by=prob_col, ascending=False, kind="mergesort")

    auc_optimal = _cost_effectiveness_auc(
        optimal_sorted,
        label_col=label_col,
        cost_col=cost_col,
    )
    auc_model = _cost_effectiveness_auc(
        model_sorted,
        label_col=label_col,
        cost_col=cost_col,
    )

    denominator = auc_optimal - float(random_auc)
    if abs(denominator) <= 1e-12:
        p_opt = 0.0
    else:
        p_opt = (auc_model - float(random_auc)) / denominator

    if return_details:
        details = {
            "auc_model": auc_model,
            "auc_optimal": auc_optimal,
            "auc_random": float(random_auc),
        }
        return float(p_opt), model_sorted, details

    return float(p_opt), model_sorted


def calculate_recall_at_cutoff(
    df_sorted: pd.DataFrame,
    cutoff_ratio: float = 0.20,
    *,
    label_col: str = "label",
    cost_col: str = "cost",
) -> float:
    missing = [col for col in (label_col, cost_col) if col not in df_sorted.columns]
    if missing:
        raise ValueError(f"Missing required columns for recall@cutoff: {missing}")

    frame = df_sorted[[label_col, cost_col]].copy()
    frame[label_col] = pd.to_numeric(frame[label_col], errors="coerce").fillna(0).astype(int)
    frame[cost_col] = pd.to_numeric(frame[cost_col], errors="coerce").fillna(0.0).astype(float)
    frame[cost_col] = frame[cost_col].clip(lower=1e-12)

    total_cost = float(frame[cost_col].sum())
    total_defects = float(frame[label_col].sum())
    if total_cost <= 0 or total_defects <= 0:
        return 0.0

    cutoff_cost = total_cost * float(cutoff_ratio)
    selected = frame.loc[frame[cost_col].cumsum() <= cutoff_cost]
    if selected.empty:
        selected = frame.iloc[:1]

    defects_found = float(selected[label_col].sum())
    return defects_found / total_defects
