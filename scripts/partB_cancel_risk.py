"""Part B Stage 2: Cancellation-risk classifier, leakage audit, cost-optimal threshold, and SHAP.

Run from repository root:
    PYTHONPATH=. python scripts/partB_cancel_risk.py
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_model_pipeline,
    compute_restaurant_freq_counts,
    make_feature_transformer,
    make_preprocessor,
)

TARGET = "cancelled"
FN_COST_INR = 120.0
FP_COST_INR = 15.0
SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = FN_COST_INR * fn + FP_COST_INR * fp
    return float(total_cost / len(y_true) * 1000.0)


def _verify_hand_metrics(y_true: np.ndarray, y_pred: np.ndarray, label: str) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    hand_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    hand_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    hand_f1 = (
        2.0 * hand_prec * hand_rec / (hand_prec + hand_rec)
        if (hand_prec + hand_rec) > 0
        else 0.0
    )

    lib_prec = float(precision_score(y_true, y_pred, zero_division=0))
    lib_rec = float(recall_score(y_true, y_pred, zero_division=0))
    lib_f1 = float(f1_score(y_true, y_pred, zero_division=0))

    assert abs(hand_prec - lib_prec) < 1e-12, f"{label} precision mismatch"
    assert abs(hand_rec - lib_rec) < 1e-12, f"{label} recall mismatch"
    assert abs(hand_f1 - lib_f1) < 1e-12, f"{label} F1 mismatch"

    print(
        f"Hand-metric assertion passed ({label}): "
        f"precision={hand_prec:.6f}, recall={hand_rec:.6f}, f1={hand_f1:.6f}"
    )
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": lib_prec,
        "recall": lib_rec,
        "f1": lib_f1,
    }


def _evaluate_oof_cv(
    pipe: Any, train_df: pd.DataFrame, y_train: np.ndarray
) -> tuple[dict[str, float], np.ndarray]:
    """Run identical 5-fold stratified CV, returning fold metrics and OOF probabilities."""
    oof_probs = np.zeros(len(y_train), dtype=float)
    precs, recs, f1s, pr_aucs, roc_aucs = [], [], [], [], []

    for tr_idx, va_idx in SKF.split(train_df, y_train):
        fold_pipe = clone(pipe)
        X_tr, y_tr = train_df.iloc[tr_idx], y_train[tr_idx]
        X_va, y_va = train_df.iloc[va_idx], y_train[va_idx]
        fold_pipe.fit(X_tr, y_tr)
        probs = fold_pipe.predict_proba(X_va)[:, 1]
        preds = (probs >= 0.5).astype(int)
        oof_probs[va_idx] = probs

        precs.append(float(precision_score(y_va, preds, zero_division=0)))
        recs.append(float(recall_score(y_va, preds, zero_division=0)))
        f1s.append(float(f1_score(y_va, preds, zero_division=0)))
        pr_aucs.append(float(average_precision_score(y_va, probs)))
        roc_aucs.append(float(roc_auc_score(y_va, probs)))

    summary = {
        "precision": float(np.mean(precs)),
        "recall": float(np.mean(recs)),
        "f1": float(np.mean(f1s)),
        "pr_auc_mean": float(np.mean(pr_aucs)),
        "pr_auc_std": float(np.std(pr_aucs, ddof=1)),
        "roc_auc": float(np.mean(roc_aucs)),
    }
    return summary, oof_probs


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    y_train = train_df[TARGET].to_numpy(dtype=int)
    y_test = test_df[TARGET].to_numpy(dtype=int)

    freq_counts = compute_restaurant_freq_counts(train_df)

    # Task 9: Framing and imbalance diagnostics
    tr_pos = int((y_train == 1).sum())
    tr_neg = int((y_train == 0).sum())
    te_pos = int((y_test == 1).sum())
    te_neg = int((y_test == 0).sum())
    train_pos_rate = tr_pos / len(y_train)
    test_pos_rate = te_pos / len(y_test)
    dummy_acc_train = 1.0 - train_pos_rate
    dummy_acc_test = 1.0 - test_pos_rate

    # Task 10: Leakage audit — train plain logistic regression WITH refund_issued and delivery_time_min
    leaky_num_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used", "refund_issued", "delivery_time_min"]
    leaky_cat_cols = ["city", "weather", "payment_mode"]
    leaky_pipe = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), leaky_num_cols),
                        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), leaky_cat_cols),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    leaky_pipe.fit(train_df, y_train)
    leaky_test_probs = leaky_pipe.predict_proba(test_df)[:, 1]
    leaky_test_roc_auc = float(roc_auc_score(y_test, leaky_test_probs))
    leaky_test_pr_auc = float(average_precision_score(y_test, leaky_test_probs))

    # Task 11: Logistic regression (default vs balanced) on leak-free feature set
    lr_default_pipe = build_model_pipeline(
        LogisticRegression(max_iter=1000, random_state=42),
        freq_counts=freq_counts,
        drop_first=True,
        scale_numeric=True,
    )
    lr_default_pipe.fit(train_df, y_train)
    lr_def_probs = lr_default_pipe.predict_proba(test_df)[:, 1]
    lr_def_preds = lr_default_pipe.predict(test_df)
    lr_def_metrics = _verify_hand_metrics(y_test, lr_def_preds, "LogReg default")

    # Select 5 test orders illustrating both predicted probabilities and hard class at 0.5
    order_indices_5 = [0, 1, 2, 3, 4]
    # Ensure at least one high-probability order is visible among the 5 examples
    high_idx = int(np.argmax(lr_def_probs))
    if high_idx not in order_indices_5:
        order_indices_5[-1] = high_idx
    five_orders_rows = []
    for idx in order_indices_5:
        oid = int(test_df.loc[idx, "order_id"])
        prob = float(lr_def_probs[idx])
        pred_cls = int(lr_def_preds[idx])
        actual = int(y_test[idx])
        five_orders_rows.append(
            [str(oid), f"{prob:.4f}", str(pred_cls), str(actual)]
        )

    lr_bal_pipe = build_model_pipeline(
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        freq_counts=freq_counts,
        drop_first=True,
        scale_numeric=True,
    )
    lr_bal_pipe.fit(train_df, y_train)
    lr_bal_preds = lr_bal_pipe.predict(test_df)
    lr_bal_metrics = _verify_hand_metrics(y_test, lr_bal_preds, "LogReg balanced")

    # Task 12: Five approaches on identical stratified 5-fold CV
    scale_pos_weight = float(tr_neg / tr_pos)
    approaches: list[tuple[str, Any]] = [
        (
            "(a) Logistic Regression (default)",
            build_model_pipeline(
                LogisticRegression(max_iter=1000, random_state=42),
                freq_counts=freq_counts,
                drop_first=True,
                scale_numeric=True,
            ),
        ),
        (
            "(b) Logistic Regression (class_weight='balanced')",
            build_model_pipeline(
                LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
                freq_counts=freq_counts,
                drop_first=True,
                scale_numeric=True,
            ),
        ),
        (
            "(c) Logistic Regression + SMOTE (imblearn Pipeline)",
            ImbPipeline(
                [
                    ("features", make_feature_transformer(freq_counts)),
                    ("preprocess", make_preprocessor(drop_first=True, scale_numeric=True)),
                    ("smote", SMOTE(random_state=42)),
                    ("model", LogisticRegression(max_iter=1000, random_state=42)),
                ]
            ),
        ),
        (
            "(d) Random Forest (class_weight='balanced')",
            build_model_pipeline(
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_leaf=10,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
                freq_counts=freq_counts,
                drop_first=False,
                scale_numeric=False,
            ),
        ),
        (
            "(e) XGBoost (scale_pos_weight)",
            build_model_pipeline(
                XGBClassifier(
                    n_estimators=120,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=5.0,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
                freq_counts=freq_counts,
                drop_first=False,
                scale_numeric=False,
            ),
        ),
    ]

    cv_results: list[tuple[str, Any, dict[str, float], np.ndarray]] = []
    for name, pipe in approaches:
        summary, oof_probs = _evaluate_oof_cv(pipe, train_df, y_train)
        cv_results.append((name, pipe, summary, oof_probs))

    ranked = sorted(cv_results, key=lambda x: x[2]["pr_auc_mean"], reverse=True)
    winner_name, winner_template, winner_summary, winner_oof_probs = ranked[0]
    runner_name, _, runner_summary, _ = ranked[1]
    pr_gap = winner_summary["pr_auc_mean"] - runner_summary["pr_auc_mean"]
    is_near_tie = pr_gap < winner_summary["pr_auc_std"]

    # Task 13: Interpretable decision tree (unpruned vs pruned) + hand Gini assertion
    dt_unpruned = build_model_pipeline(
        DecisionTreeClassifier(criterion="gini", random_state=42),
        freq_counts=freq_counts,
        drop_first=False,
        scale_numeric=False,
    )
    dt_unpruned.fit(train_df, y_train)
    dt_unpruned_tr_pr = float(average_precision_score(y_train, dt_unpruned.predict_proba(train_df)[:, 1]))
    dt_unpruned_te_pr = float(average_precision_score(y_test, dt_unpruned.predict_proba(test_df)[:, 1]))

    dt_pruned = build_model_pipeline(
        DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=30, random_state=42),
        freq_counts=freq_counts,
        drop_first=False,
        scale_numeric=False,
    )
    dt_pruned.fit(train_df, y_train)
    dt_pruned_tr_pr = float(average_precision_score(y_train, dt_pruned.predict_proba(train_df)[:, 1]))
    dt_pruned_te_pr = float(average_precision_score(y_test, dt_pruned.predict_proba(test_df)[:, 1]))

    p0 = tr_neg / len(y_train)
    p1 = tr_pos / len(y_train)
    hand_root_gini = 1.0 - (p0**2 + p1**2)
    lib_root_gini = float(dt_pruned.named_steps["model"].tree_.impurity[0])
    assert abs(hand_root_gini - lib_root_gini) < 1e-9, (
        f"Root Gini mismatch: hand={hand_root_gini}, lib={lib_root_gini}"
    )
    print(f"Root Gini assertion passed: hand={hand_root_gini:.12f}, sklearn={lib_root_gini:.12f}")

    pruned_feat_names = list(dt_pruned.named_steps["preprocess"].get_feature_names_out())
    pruned_tree_rules = export_text(
        dt_pruned.named_steps["model"],
        feature_names=pruned_feat_names,
        max_depth=4,
    )

    # Task 14: Threshold tuning by business cost on OOF predictions ONLY (0.05..0.95 step 0.01)
    thresholds = np.round(np.arange(0.05, 0.955, 0.01), 2)
    sweep_records = []
    for thr in thresholds:
        preds = (winner_oof_probs >= thr).astype(int)
        cost = _cost_per_1000(y_train, preds)
        rec = float(recall_score(y_train, preds, zero_division=0))
        prec = float(precision_score(y_train, preds, zero_division=0))
        sweep_records.append((float(thr), cost, rec, prec))

    best_thr, best_oof_cost, best_oof_rec, best_oof_prec = min(
        sweep_records, key=lambda x: x[1]
    )

    # Refit winning pipeline on full training data and evaluate on test set
    final_cancel_pipe = clone(winner_template)
    final_cancel_pipe.fit(train_df, y_train)
    test_probs = final_cancel_pipe.predict_proba(test_df)[:, 1]
    test_pr_auc = float(average_precision_score(y_test, test_probs))
    test_roc_auc = float(roc_auc_score(y_test, test_probs))

    test_preds_opt = (test_probs >= best_thr).astype(int)
    test_preds_050 = (test_probs >= 0.50).astype(int)

    cm_opt = confusion_matrix(y_test, test_preds_opt, labels=[0, 1])
    tn_opt, fp_opt, fn_opt, tp_opt = [int(x) for x in cm_opt.ravel()]
    cost_opt_test = _cost_per_1000(y_test, test_preds_opt)
    rec_opt_test = float(recall_score(y_test, test_preds_opt, zero_division=0))
    prec_opt_test = float(precision_score(y_test, test_preds_opt, zero_division=0))

    cm_050 = confusion_matrix(y_test, test_preds_050, labels=[0, 1])
    tn_050, fp_050, fn_050, tp_050 = [int(x) for x in cm_050.ravel()]
    cost_050_test = _cost_per_1000(y_test, test_preds_050)
    rec_050_test = float(recall_score(y_test, test_preds_050, zero_division=0))
    prec_050_test = float(precision_score(y_test, test_preds_050, zero_division=0))

    # Save models/cancel_threshold.json
    thr_payload = {
        "threshold": round(best_thr, 2),
        "model": winner_name,
        "fn_cost_inr": FN_COST_INR,
        "fp_cost_inr": FP_COST_INR,
        "oof_cost_per_1000": round(best_oof_cost, 4),
        "test_cost_per_1000": round(cost_opt_test, 4),
        "test_pr_auc": round(test_pr_auc, 6),
        "test_roc_auc": round(test_roc_auc, 6),
        "test_recall": round(rec_opt_test, 6),
        "test_precision": round(prec_opt_test, 6),
    }
    with open("models/cancel_threshold.json", "w", encoding="utf-8") as f:
        json.dump(thr_payload, f, indent=2)

    # Task 15: SHAP TreeExplainer on XGBoost model
    xgb_pipe_shap = clone(approaches[4][1])
    xgb_pipe_shap.fit(train_df, y_train)
    xgb_model = xgb_pipe_shap.named_steps["model"]
    xgb_prep = xgb_pipe_shap.named_steps["preprocess"]
    xgb_feat_names = list(xgb_prep.get_feature_names_out())
    X_test_xgb = xgb_prep.transform(xgb_pipe_shap.named_steps["features"].transform(test_df))
    xgb_test_probs = xgb_model.predict_proba(X_test_xgb)[:, 1]
    xgb_raw_margins = xgb_model.predict(X_test_xgb, output_margin=True)

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test_xgb)
    base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top5_shap = sorted(
        zip(xgb_feat_names, mean_abs_shap), key=lambda x: x[1], reverse=True
    )[:5]

    sorted_risk_idx = np.argsort(xgb_test_probs)
    idx_low = int(sorted_risk_idx[0])
    idx_med = int(sorted_risk_idx[len(sorted_risk_idx) // 2])
    idx_high = int(sorted_risk_idx[-1])
    shap_case_specs = [
        ("Highest predicted risk", idx_high),
        ("Median predicted risk", idx_med),
        ("Lowest predicted risk", idx_low),
    ]

    shap_case_rows = []
    shap_explanations = []
    for label, idx in shap_case_specs:
        sv = shap_values[idx]
        reconstructed = base_value + float(sv.sum())
        raw_margin = float(xgb_raw_margins[idx])
        diff = abs(reconstructed - raw_margin)
        assert diff < 1e-4, f"SHAP additivity failed for {label}: diff={diff}"
        top3_idx = np.argsort(np.abs(sv))[::-1][:3]
        top3_str = "; ".join(f"{xgb_feat_names[j]} ({sv[j]:+.4f})" for j in top3_idx)
        oid = int(test_df.loc[idx, "order_id"])
        prob = float(xgb_test_probs[idx])
        shap_case_rows.append(
            [
                label,
                str(oid),
                f"{prob:.4f}",
                f"{base_value:+.4f}",
                f"{reconstructed:+.4f}",
                f"{raw_margin:+.4f}",
                f"{diff:.2e}",
                top3_str,
            ]
        )
        # Plain-language ops explanation
        city = test_df.loc[idx, "city"]
        pay = test_df.loc[idx, "payment_mode"]
        weather = test_df.loc[idx, "weather"]
        dist = test_df.loc[idx, "distance_km"]
        load = test_df.loc[idx, "rider_load"]
        dist_txt = "missing distance" if pd.isna(dist) else f"{dist:.1f} km distance"
        load_txt = "missing rider load" if pd.isna(load) else f"rider load {int(load)}"
        weather_txt = "unknown weather" if pd.isna(weather) else str(weather)
        top_driver = xgb_feat_names[top3_idx[0]]
        if label.startswith("Highest"):
            sentence = (
                f"- **{label} (order `{oid}`, risk `{prob:.1%}`)**: High cancellation alert driven primarily by `{top_driver}` "
                f"({pay.upper()} payment, {weather_txt}, {dist_txt}, {load_txt} in {city}); operations should place a proactive confirmation call before dispatch."
            )
        elif label.startswith("Median"):
            sentence = (
                f"- **{label} (order `{oid}`, risk `{prob:.1%}`)**: Typical risk profile in {city} ({pay.upper()}, {weather_txt}, {dist_txt}, {load_txt}) "
                f"where `{top_driver}` pushes risk modestly from baseline without triggering urgent intervention."
            )
        else:
            sentence = (
                f"- **{label} (order `{oid}`, risk `{prob:.1%}`)**: Very safe order in {city} ({pay.upper()}, {weather_txt}, {dist_txt}, {load_txt}) "
                f"where `{top_driver}` strongly reduces log-odds below baseline, requiring no intervention."
            )
        shap_explanations.append(sentence)

    print("SHAP additivity assertions passed for all 3 test orders (max diff < 1e-4).")

    # Task 16: Save final fitted pipeline (starts with build_features) under 25 MB
    model_path = Path("models/cancel_pipeline.joblib")
    joblib.dump(final_cancel_pipe, model_path, compress=3)
    model_size_bytes = model_path.stat().st_size
    model_size_mb = model_size_bytes / (1024 * 1024)
    assert model_size_mb < 25.0, f"cancel_pipeline.joblib too large: {model_size_mb:.2f} MB"
    model_sha256 = sha256_file(model_path)

    reloaded = joblib.load(model_path)
    sample5_probs = reloaded.predict_proba(test_df.head(5))[:, 1]
    assert np.allclose(sample5_probs, test_probs[:5], atol=1e-9), "Reloaded cancel pipeline mismatch"

    # Prepare markdown tables
    cv_table_rows = [
        [
            name,
            f"{s['precision']:.4f}",
            f"{s['recall']:.4f}",
            f"{s['f1']:.4f}",
            f"{s['pr_auc_mean']:.4f}",
            f"{s['pr_auc_std']:.4f}",
            f"{s['roc_auc']:.4f}",
        ]
        for name, _, s, _ in cv_results
    ]

    leakage_rows = [
        ["refund_issued", "Excluded (Leaky)", "Recorded only after order outcome (100% of cancelled orders get a refund); unavailable at order placement."],
        ["delivery_time_min", "Excluded (Leaky)", "Actual realised delivery duration observed only after completion; unavailable at order placement."],
        ["order_id", "Excluded", "Arbitrary sequential identifier with no generalisable risk signal."],
        ["customer_id", "Excluded", "High-cardinality user identifier; omitted to prevent overfitting to historical IDs."],
        ["is_value_outlier", "Excluded", "Audit flag derived from training IQR fences; raw order_value_inr already encodes basket size."],
        ["cancelled", "Excluded (Target)", "Binary classification target variable."],
        ["prep_time_min", "Kept (Available)", "Consistent with Stage 1: treated as live restaurant prep-time estimate available at checkout."],
        ["rider_load", "Kept (Available)", "Consistent with Stage 1: treated as live active-order load of the local rider pool at order placement."],
    ]

    # Sample key points from threshold sweep for readability
    key_thrs = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 0.90]
    if round(best_thr, 2) not in key_thrs:
        key_thrs.append(round(best_thr, 2))
    key_thrs = sorted(set(key_thrs))
    sweep_map = {round(t, 2): (c, r, p) for t, c, r, p in sweep_records}
    sweep_rows = [
        [
            f"{t:.2f}" + (" (optimal)" if abs(t - best_thr) < 1e-6 else ""),
            f"{sweep_map[t][0]:.2f}",
            f"{sweep_map[t][1]:.4f}",
            f"{sweep_map[t][2]:.4f}",
        ]
        for t in key_thrs
        if t in sweep_map
    ]

    thr_compare_rows = [
        [
            f"Cost-optimal ({best_thr:.2f})",
            f"{cost_opt_test:.2f}",
            f"{rec_opt_test:.4f}",
            f"{prec_opt_test:.4f}",
            f"TN={tn_opt}, FP={fp_opt}, FN={fn_opt}, TP={tp_opt}",
        ],
        [
            "Default (0.50)",
            f"{cost_050_test:.2f}",
            f"{rec_050_test:.4f}",
            f"{prec_050_test:.4f}",
            f"TN={tn_050}, FP={fp_050}, FN={fn_050}, TP={tp_050}",
        ],
    ]

    near_tie_note = (
        f"Note on near-tie: the top two models (`{winner_name}` at `{winner_summary['pr_auc_mean']:.4f}` and "
        f"`{runner_name}` at `{runner_summary['pr_auc_mean']:.4f}`) differ by `{pr_gap:.4f}`, which is smaller than "
        f"one fold standard deviation (`{winner_summary['pr_auc_std']:.4f}`). We report this near-tie transparently "
        f"and still select `{winner_name}` by the pre-specified highest mean CV PR-AUC criterion."
        if is_near_tie
        else f"`{winner_name}` leads `{runner_name}` by `{pr_gap:.4f}`, exceeding one fold standard deviation (`{winner_summary['pr_auc_std']:.4f}`)."
    )

    report = f"""# Part B, Stage 2 — Cancellation-Risk Classifier

## 1. Framing and Class-Imbalance Diagnostics

- **Positive class**: `cancelled = 1` (order cancelled before delivery).
- **Class counts**:
  - Training set (`n = {len(y_train):,}`): `{tr_pos:,}` cancelled (`{train_pos_rate:.4%}`), `{tr_neg:,}` completed (`{1 - train_pos_rate:.4%}`).
  - Test set (`n = {len(y_test):,}`): `{te_pos:,}` cancelled (`{test_pos_rate:.4%}`), `{te_neg:,}` completed (`{1 - test_pos_rate:.4%}`).
- **Baselines**:
  - "Never cancelled" dummy classifier accuracy: `{dummy_acc_train:.4f}` (train), **`{dummy_acc_test:.4f}`** (test).
  - No-skill classifier Precision-Recall AUC (equals positive rate): `{train_pos_rate:.4f}` (train), **`{test_pos_rate:.4f}`** (test).
- **Why PR-AUC over Accuracy and ROC-AUC**: Because ~93.5% of orders are not cancelled, a trivial model that never flags an order achieves ~93.5% accuracy while catching zero cancellations, and ROC-AUC can look deceptively high because massive true-negative counts keep the false-positive rate small even when false alarms overwhelm true alerts. Precision-Recall AUC directly evaluates the trade-off between catching real cancellations (recall) and keeping proactive calls actionable (precision) on the rare positive class.

## 2. Leakage Audit with Evidence

Training a plain logistic regression with `refund_issued` and `delivery_time_min` included produces an artificially inflated test **ROC-AUC = `{leaky_test_roc_auc:.4f}`** (PR-AUC = `{leaky_test_pr_auc:.4f}`). Both columns are post-outcome variables unavailable when an order is placed: `refund_issued` is recorded only after a cancellation or failed delivery occurs, and `delivery_time_min` is observed only after delivery finishes. Both are removed immediately and excluded from every subsequent model.

### Leakage Register (Order-Time Cancellation Risk)

{_md_table(["Column", "Status", "Reason / Availability Decision"], leakage_rows)}

## 3. Logistic Regression (Default vs Class-Weighted, Leak-Free)

| Variant (Threshold 0.50, Test Set) | TN | FP | FN | TP | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Default Logistic Regression | {lr_def_metrics['tn']:,} | {lr_def_metrics['fp']:,} | {lr_def_metrics['fn']:,} | {lr_def_metrics['tp']:,} | {lr_def_metrics['precision']:.4f} | {lr_def_metrics['recall']:.4f} | {lr_def_metrics['f1']:.4f} |
| Balanced Logistic Regression (`class_weight='balanced'`) | {lr_bal_metrics['tn']:,} | {lr_bal_metrics['fp']:,} | {lr_bal_metrics['fn']:,} | {lr_bal_metrics['tp']:,} | {lr_bal_metrics['precision']:.4f} | {lr_bal_metrics['recall']:.4f} | {lr_bal_metrics['f1']:.4f} |

- **Hand-computed metric assertions**: Precision, recall, and F1 computed directly from `(TN, FP, FN, TP)` matched scikit-learn's library metrics to within `1e-12` for both variants.

### Predicted Probabilities vs Hard Class Predictions (5 Test Orders, Default LogReg)

{_md_table(["order_id", "Predicted Probability", "Hard Prediction (0.50)", "Actual cancelled"], five_orders_rows)}

Hard predictions at 0.50 discard ranking information—orders with 0.03 and 0.45 risk both map to `0`—whereas continuous probabilities allow cost-sensitive threshold selection.

## 4. Five-Approach Comparison (Identical Stratified 5-Fold CV, Seed 42)

All five approaches used the exact same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` splits. For approach (c), SMOTE runs strictly inside each training fold via `imblearn.pipeline.Pipeline`; validation folds and the test set are never oversampled. For approach (e), `scale_pos_weight = {tr_neg}/{tr_pos} = {scale_pos_weight:.2f}`.

{_md_table(["Approach", "CV Precision", "CV Recall", "CV F1", "CV PR-AUC Mean", "CV PR-AUC Std", "CV ROC-AUC"], cv_table_rows)}

- **Winner by mean CV PR-AUC**: **`{winner_name}`** (`PR-AUC = {winner_summary['pr_auc_mean']:.4f} +/- {winner_summary['pr_auc_std']:.4f}`).
- {near_tie_note}

## 5. Interpretable Decision Tree, Pruning, and Hand-Computed Root Gini

| Decision Tree Variant | Train PR-AUC | Test PR-AUC | Train–Test Gap |
| --- | --- | --- | --- |
| Unpruned (`max_depth=None`) | {dt_unpruned_tr_pr:.4f} | {dt_unpruned_te_pr:.4f} | {dt_unpruned_tr_pr - dt_unpruned_te_pr:.4f} |
| Pruned (`max_depth=4, min_samples_leaf=30`) | {dt_pruned_tr_pr:.4f} | {dt_pruned_te_pr:.4f} | {dt_pruned_tr_pr - dt_pruned_te_pr:.4f} |

Pruning reduces the train–test PR-AUC gap from `{dt_unpruned_tr_pr - dt_unpruned_te_pr:.4f}` to `{dt_pruned_tr_pr - dt_pruned_te_pr:.4f}` while raising test PR-AUC from `{dt_unpruned_te_pr:.4f}` to `{dt_pruned_te_pr:.4f}` by eliminating deep leaf memorisation.

- **Root Gini impurity assertion**:
  - Hand formula `1 - (p0^2 + p1^2)` with `p0 = {p0:.6f}`, `p1 = {p1:.6f}` -> **`{hand_root_gini:.12f}`**
  - scikit-learn `tree_.impurity[0]` -> **`{lib_root_gini:.12f}`** (`abs diff < 1e-9` passed).

### Pruned Tree Rules (`max_depth = 4`)

```text
{pruned_tree_rules.strip()}
```

## 6. Cost-Based Threshold Tuning (INR 120/Miss, INR 15/False Alarm)

Thresholds `0.05` to `0.95` (step `0.01`) were swept strictly on the training **out-of-fold** probabilities of `{winner_name}` (test set untouched).

### Selected Threshold Sweep Points (Training OOF)

{_md_table(["Threshold", "OOF Expected Cost (INR / 1,000 orders)", "OOF Recall", "OOF Precision"], sweep_rows)}

- **Chosen threshold**: **`{best_thr:.2f}`** (minimum OOF expected cost = `INR {best_oof_cost:.2f}` per 1,000 orders; saved in `models/cancel_threshold.json`).

### Test-Set Evaluation at Cost-Optimal Threshold vs Default 0.50 (`{winner_name}`, Test PR-AUC = `{test_pr_auc:.4f}`, ROC-AUC = `{test_roc_auc:.4f}`)

{_md_table(["Threshold", "Test Cost (INR / 1,000 orders)", "Test Recall", "Test Precision", "Confusion Matrix"], thr_compare_rows)}

## 7. Model Explainability with SHAP (`TreeExplainer` on XGBoost)

### Global Top 5 Features by Mean Absolute SHAP Value

{_md_table(["Rank", "Feature", "Mean |SHAP| (log-odds)"], [[str(i + 1), f, f"{v:.4f}"] for i, (f, v) in enumerate(top5_shap)])}

### Local Explanations and Additivity Check (Raw Log-Odds Margin)

{_md_table(["Case", "order_id", "Pred Prob", "Base Value", "Base + Sum(SHAP)", "Raw Margin", "Abs Diff", "Top 3 Contributions"], shap_case_rows)}

All three orders satisfy `|base_value + sum(SHAP) - output_margin| < 1e-4`.

### Plain-Language Operations Summary

{chr(10).join(shap_explanations)}

## 8. Saved Pipeline Artefacts

- **Pipeline**: `models/cancel_pipeline.joblib` (first step: `FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}})`)
  - File size: `{model_size_mb:.4f} MB` (`{model_size_bytes:,}` bytes — under 25 MB)
  - SHA-256: `{model_sha256}`
  - Reload check: 5-row test probabilities matched within `1e-9`.
- **Threshold file**: `models/cancel_threshold.json` (`threshold = {best_thr:.2f}`).
"""

    with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
        f.write(report)

    print(
        f"Part B Stage 2 complete | winner={winner_name} | cv_pr_auc={winner_summary['pr_auc_mean']:.4f} | "
        f"best_thr={best_thr:.2f} | test_cost={cost_opt_test:.2f} INR/1000 (vs 0.50: {cost_050_test:.2f}) | "
        f"test_pr_auc={test_pr_auc:.4f} | artifact_mb={model_size_mb:.4f}"
    )


if __name__ == "__main__":
    main()
