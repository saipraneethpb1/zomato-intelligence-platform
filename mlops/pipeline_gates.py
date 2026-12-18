"""Release gates (data quality, model quality, output contract) for CI/CD promotion.

Run passing gate check:
    PYTHONPATH=. python mlops/pipeline_gates.py

Run deliberate failing gate demonstration:
    PYTHONPATH=. python mlops/pipeline_gates.py --fail-demo
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.features import SERVING_RAW_INPUT_COLUMNS


def run_data_quality_gate(
    train_df: pd.DataFrame,
    eta_pipeline: Any,
    min_minority_share: float = 0.05,
) -> tuple[bool, list[str]]:
    """Gate 1: Verify imputed completeness, expected feature count, binary target, variance, and class balance."""
    reasons: list[str] = []

    # 1. Exact expected raw input feature presence
    missing_cols = [c for c in SERVING_RAW_INPUT_COLUMNS if c not in train_df.columns]
    if missing_cols:
        reasons.append(f"Missing expected input columns: {missing_cols}")
        return False, reasons

    # 2. Zero missing values after the pipeline's imputation step
    feat_df = eta_pipeline.named_steps["features"].transform(train_df)
    X_proc = eta_pipeline.named_steps["preprocess"].transform(feat_df)
    X_arr = X_proc.toarray() if hasattr(X_proc, "toarray") else np.asarray(X_proc)
    n_nans = int(np.isnan(X_arr).sum())
    if n_nans > 0:
        reasons.append(f"Found {n_nans} NaN values after pipeline imputation.")

    expected_proc_cols = len(eta_pipeline.named_steps["preprocess"].get_feature_names_out())
    if X_arr.shape[1] != expected_proc_cols:
        reasons.append(
            f"Unexpected preprocessed feature count: got {X_arr.shape[1]}, expected {expected_proc_cols}."
        )

    # 3. Binary cancelled target
    if "cancelled" not in train_df.columns:
        reasons.append("Target column 'cancelled' is missing.")
    else:
        target_vals = set(train_df["cancelled"].dropna().unique().tolist())
        if target_vals != {0, 1}:
            reasons.append(f"Target 'cancelled' is not strictly binary {{0, 1}}: got {target_vals}.")
        else:
            pos_share = float(train_df["cancelled"].mean())
            minority_share = min(pos_share, 1.0 - pos_share)
            if minority_share < min_minority_share:
                reasons.append(
                    f"Minority class share {minority_share:.4f} is below threshold {min_minority_share:.4f}."
                )

    # 4. No constant input feature column
    constant_cols = [
        c for c in SERVING_RAW_INPUT_COLUMNS if train_df[c].nunique(dropna=True) <= 1
    ]
    if constant_cols:
        reasons.append(f"Constant feature column(s) detected: {constant_cols}.")

    passed = len(reasons) == 0
    if passed:
        reasons.append(
            f"All data checks passed: 0 NaNs after imputation, {expected_proc_cols} transformed features, "
            f"binary target with minority share {min(float(train_df['cancelled'].mean()), 1 - float(train_df['cancelled'].mean())):.4f} >= {min_minority_share:.2f}, no constant features."
        )
    return passed, reasons


def run_model_gate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    eta_pipeline: Any,
    cancel_pipeline: Any,
) -> tuple[bool, list[str]]:
    """Gate 2: Verify ETA >= 30% RMSE reduction vs baseline, cancel PR-AUC >= 2x pos rate, and no NaN probs."""
    reasons: list[str] = []

    y_eta_test = test_df["delivery_time_min"].to_numpy(dtype=float)
    baseline_eta = float(train_df["delivery_time_min"].mean())
    baseline_rmse = float(root_mean_squared_error(y_eta_test, np.full_like(y_eta_test, baseline_eta)))
    eta_pred = eta_pipeline.predict(test_df)
    eta_rmse = float(root_mean_squared_error(y_eta_test, eta_pred))
    reduction = 1.0 - eta_rmse / baseline_rmse
    if reduction < 0.30:
        reasons.append(
            f"ETA RMSE reduction {reduction:.2%} is below the 30.0% minimum requirement (RMSE={eta_rmse:.4f}, baseline={baseline_rmse:.4f})."
        )

    y_cancel_test = test_df["cancelled"].to_numpy(dtype=int)
    pos_rate = float(y_cancel_test.mean())
    cancel_probs = cancel_pipeline.predict_proba(test_df)[:, 1]
    if np.isnan(cancel_probs).any():
        reasons.append("Cancel-risk predicted probabilities contain NaN values.")
    else:
        pr_auc = float(average_precision_score(y_cancel_test, cancel_probs))
        if pr_auc < 2.0 * pos_rate:
            reasons.append(
                f"Cancel-risk PR-AUC {pr_auc:.4f} is below 2x positive rate ({2.0 * pos_rate:.4f})."
            )

    passed = len(reasons) == 0
    if passed:
        reasons.append(
            f"Model checks passed: ETA RMSE={eta_rmse:.4f} (-{reduction:.2%} vs baseline {baseline_rmse:.4f}), "
            f"cancel PR-AUC={average_precision_score(y_cancel_test, cancel_probs):.4f} (>= 2x {pos_rate:.4f}), 0 NaN probabilities."
        )
    return passed, reasons


def run_output_gate(
    test_df: pd.DataFrame,
    eta_pipeline: Any,
    cancel_pipeline: Any,
    threshold: float,
) -> tuple[bool, list[str]]:
    """Gate 3: Verify cancel labels strictly in {0, 1} and ETA predictions strictly positive."""
    reasons: list[str] = []

    eta_pred = eta_pipeline.predict(test_df)
    if np.isnan(eta_pred).any() or bool((eta_pred <= 0).any()):
        reasons.append(
            f"Non-positive or NaN ETA predictions detected (min={float(np.nanmin(eta_pred)):.4f})."
        )

    probs = cancel_pipeline.predict_proba(test_df)[:, 1]
    labels = (probs >= threshold).astype(int)
    label_set = set(np.unique(labels).tolist())
    if not label_set.issubset({0, 1}):
        reasons.append(f"Invalid cancel-risk labels produced: {label_set}.")

    passed = len(reasons) == 0
    if passed:
        reasons.append(
            f"Output checks passed: all {len(eta_pred)} ETA predictions > 0 (min={float(eta_pred.min()):.2f} min), "
            f"cancel labels strictly in {{0, 1}} ({int(labels.sum())} flagged at threshold {threshold:.2f})."
        )
    return passed, reasons


def evaluate_all_gates(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    min_minority_share: float = 0.05,
) -> tuple[bool, list[dict[str, Any]]]:
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    with open("models/cancel_threshold.json", "r", encoding="utf-8") as f:
        thr = float(json.load(f)["threshold"])

    g1_ok, g1_reasons = run_data_quality_gate(
        train_df, eta_pipe, min_minority_share=min_minority_share
    )
    g2_ok, g2_reasons = run_model_gate(train_df, test_df, eta_pipe, cancel_pipe)
    g3_ok, g3_reasons = run_output_gate(test_df, eta_pipe, cancel_pipe, thr)

    results = [
        {"gate": "Data-Quality Gate", "passed": g1_ok, "reasons": g1_reasons},
        {"gate": "Model Gate", "passed": g2_ok, "reasons": g2_reasons},
        {"gate": "Output Gate", "passed": g3_ok, "reasons": g3_reasons},
    ]
    all_ok = all(r["passed"] for r in results)
    return all_ok, results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MLOps release gates.")
    parser.add_argument(
        "--fail-demo",
        action="store_true",
        help="Corrupt a copy of training data (constant distance_km column) to verify gate rejection.",
    )
    parser.add_argument(
        "--min-minority-share",
        type=float,
        default=0.05,
        help="Configurable minimum minority-class share threshold (default 0.05).",
    )
    args = parser.parse_args()

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")

    if args.fail_demo:
        print("Running deliberate FAIL demo: setting 'distance_km' constant (= 5.0) in training copy...")
        train_df = train_df.copy()
        train_df["distance_km"] = 5.0

    all_ok, results = evaluate_all_gates(
        train_df, test_df, min_minority_share=args.min_minority_share
    )
    for res in results:
        status = "PASS" if res["passed"] else "FAIL"
        print(f"[{status}] {res['gate']}")
        for reason in res["reasons"]:
            print(f"       - {reason}")

    if not all_ok:
        print("Release gate check FAILED -> exiting with status 1.")
        sys.exit(1)
    print("All three release gates PASSED -> exiting with status 0.")


if __name__ == "__main__":
    main()
