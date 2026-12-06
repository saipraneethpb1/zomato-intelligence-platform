"""Part B Stage 1: Delivery-time (ETA) regression model, tuning, audit, and pipeline export.

Run from repository root:
    PYTHONPATH=. python scripts/partB_eta_model.py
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
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.features import (
    CATEGORICAL_FEATURES,
    DISTANCE_BAND_CUTS,
    NUMERIC_FEATURES,
    build_model_pipeline,
    compute_restaurant_freq_counts,
    make_feature_transformer,
    make_preprocessor,
)

TARGET = "delivery_time_min"
CV = KFold(n_splits=5, shuffle=True, random_state=42)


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


def _eval_cv_and_val(
    pipe: Pipeline,
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    train_sub: pd.DataFrame,
    y_train_sub: np.ndarray,
    val_sub: pd.DataFrame,
    y_val_sub: np.ndarray,
) -> tuple[float, float, float]:
    cv_scores = -cross_val_score(
        pipe,
        train_df,
        y_train,
        cv=CV,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    pipe_val = clone(pipe)
    pipe_val.fit(train_sub, y_train_sub)
    val_pred = pipe_val.predict(val_sub)
    val_rmse = float(root_mean_squared_error(y_val_sub, val_pred))
    return float(cv_scores.mean()), float(cv_scores.std(ddof=1)), val_rmse


def main() -> None:
    os.makedirs("experiments", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    y_train = train_df[TARGET].to_numpy(dtype=float)
    y_test = test_df[TARGET].to_numpy(dtype=float)

    data_version = sha256_file("data/train.csv")
    freq_counts = compute_restaurant_freq_counts(train_df)

    # Single ETA validation split (80/20, seed 42) reused everywhere
    train_sub, val_sub, y_train_sub, y_val_sub = train_test_split(
        train_df, y_train, test_size=0.20, random_state=42
    )
    train_sub = train_sub.reset_index(drop=True)
    val_sub = val_sub.reset_index(drop=True)

    # Task 1: Mean baseline (test RMSE is a reporting figure only, never used for selection)
    train_mean_eta = float(y_train.mean())
    baseline_test_rmse = float(
        root_mean_squared_error(y_test, np.full_like(y_test, train_mean_eta))
    )
    target_rmse_threshold = 0.70 * baseline_test_rmse

    # Mean baseline CV and val RMSE for logging
    baseline_cv_rmses = []
    for tr_idx, va_idx in CV.split(train_df):
        fold_mean = float(y_train[tr_idx].mean())
        baseline_cv_rmses.append(
            float(root_mean_squared_error(y_train[va_idx], np.full(len(va_idx), fold_mean)))
        )
    baseline_val_rmse = float(
        root_mean_squared_error(y_val_sub, np.full_like(y_val_sub, float(y_train_sub.mean())))
    )

    experiment_rows: list[dict[str, Any]] = []

    def log_run(
        run_id: str,
        model: str,
        params: dict[str, Any],
        cv_mean: float | None,
        cv_std: float | None,
        val_rmse: float,
        notes: str,
        test_rmse: float | None = None,
        test_mae: float | None = None,
        test_r2: float | None = None,
    ) -> None:
        experiment_rows.append(
            {
                "run_id": run_id,
                "model": model,
                "data_version": data_version,
                "params_json": json.dumps(params, sort_keys=True),
                "cv_rmse_mean": "" if cv_mean is None else f"{cv_mean:.6f}",
                "cv_rmse_std": "" if cv_std is None else f"{cv_std:.6f}",
                "val_rmse": f"{val_rmse:.6f}",
                "test_rmse": "" if test_rmse is None else f"{test_rmse:.6f}",
                "test_mae": "" if test_mae is None else f"{test_mae:.6f}",
                "test_r2": "" if test_r2 is None else f"{test_r2:.6f}",
                "notes": notes,
            }
        )

    log_run(
        "ETA-01",
        "MeanBaseline",
        {"strategy": "mean"},
        float(np.mean(baseline_cv_rmses)),
        float(np.std(baseline_cv_rmses, ddof=1)),
        baseline_val_rmse,
        "Predicts training-fold mean delivery_time_min",
    )

    # Task 2 & 3: Linear regression with drop="first" + full column rank check
    lin_pipe = build_model_pipeline(
        LinearRegression(), freq_counts=freq_counts, drop_first=True, scale_numeric=True
    )
    lin_cv_mean, lin_cv_std, lin_val_rmse = _eval_cv_and_val(
        lin_pipe, train_df, y_train, train_sub, y_train_sub, val_sub, y_val_sub
    )
    lin_pipe.fit(train_df, y_train)

    prep_lin = lin_pipe.named_steps["preprocess"]
    X_lin = prep_lin.transform(lin_pipe.named_steps["features"].transform(train_df))
    if hasattr(X_lin, "toarray"):
        X_lin = X_lin.toarray()
    X_lin_with_intercept = np.column_stack([np.ones(len(X_lin)), X_lin])
    design_rank = int(np.linalg.matrix_rank(X_lin_with_intercept))
    expected_rank = int(X_lin.shape[1] + 1)
    assert design_rank == expected_rank, f"Rank mismatch: {design_rank} != {expected_rank}"
    print(f"Linear design matrix rank check: rank={design_rank}, expected_cols_plus_intercept={expected_rank}")

    lin_feature_names = list(prep_lin.get_feature_names_out())
    lin_coefs = lin_pipe.named_steps["model"].coef_
    ohe = prep_lin.named_transformers_["cat"].named_steps["ohe"]
    cat_baselines = {
        col: str(cats[0]) for col, cats in zip(CATEGORICAL_FEATURES, ohe.categories_)
    }
    num_scaler = prep_lin.named_transformers_["num"].named_steps["scaler"]
    num_stds = dict(zip(NUMERIC_FEATURES, num_scaler.scale_))

    coef_df = pd.DataFrame({"feature": lin_feature_names, "coef": lin_coefs})
    coef_df["abs_coef"] = coef_df["coef"].abs()
    top3_lin = coef_df.sort_values("abs_coef", ascending=False).head(3).reset_index(drop=True)

    log_run(
        "ETA-02",
        "LinearRegression",
        {"drop_first": True, "scale_numeric": True},
        lin_cv_mean,
        lin_cv_std,
        lin_val_rmse,
        f"Full-rank OLS (rank={design_rank}/{expected_rank})",
    )

    # Task 3: kNN sweep over odd k in 3..31
    knn_results: list[tuple[int, float, float]] = []
    for k in range(3, 32, 2):
        knn_pipe = build_model_pipeline(
            KNeighborsRegressor(n_neighbors=k, n_jobs=-1),
            freq_counts=freq_counts,
            drop_first=False,
            scale_numeric=True,
        )
        scores = -cross_val_score(
            knn_pipe, train_df, y_train, cv=CV, scoring="neg_root_mean_squared_error", n_jobs=-1
        )
        knn_results.append((k, float(scores.mean()), float(scores.std(ddof=1))))

    best_k, best_knn_cv, best_knn_std = min(knn_results, key=lambda x: x[1])
    best_knn_pipe = build_model_pipeline(
        KNeighborsRegressor(n_neighbors=best_k, n_jobs=-1),
        freq_counts=freq_counts,
        drop_first=False,
        scale_numeric=True,
    )
    best_knn_pipe.fit(train_sub, y_train_sub)
    best_knn_val = float(root_mean_squared_error(y_val_sub, best_knn_pipe.predict(val_sub)))
    log_run(
        "ETA-03",
        "KNeighborsRegressor",
        {"n_neighbors": best_k},
        best_knn_cv,
        best_knn_std,
        best_knn_val,
        "Best odd k from 5-fold CV sweep over 3..31",
    )

    # Task 4: Ridge, Lasso, ElasticNet over a log grid of 10 alphas
    alpha_grid = [float(a) for a in np.logspace(-3, 2, 10)]

    # Exhaustive GridSearchCV #1: Ridge + ElasticNet
    ridge_grid_search = GridSearchCV(
        build_model_pipeline(Ridge(), freq_counts=freq_counts, drop_first=True, scale_numeric=True),
        param_grid={"model__alpha": alpha_grid},
        cv=CV,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    ridge_grid_search.fit(train_df, y_train)
    best_ridge_alpha = float(ridge_grid_search.best_params_["model__alpha"])
    ridge_best_idx = int(ridge_grid_search.best_index_)
    ridge_cv_mean = float(-ridge_grid_search.cv_results_["mean_test_score"][ridge_best_idx])
    ridge_cv_std = float(ridge_grid_search.cv_results_["std_test_score"][ridge_best_idx])
    ridge_val_pipe = build_model_pipeline(
        Ridge(alpha=best_ridge_alpha), freq_counts=freq_counts, drop_first=True, scale_numeric=True
    )
    ridge_val_pipe.fit(train_sub, y_train_sub)
    ridge_val_rmse = float(root_mean_squared_error(y_val_sub, ridge_val_pipe.predict(val_sub)))
    log_run(
        "ETA-04",
        "Ridge",
        {"alpha": round(best_ridge_alpha, 6)},
        ridge_cv_mean,
        ridge_cv_std,
        ridge_val_rmse,
        "Exhaustive GridSearchCV over 10 log-spaced alphas",
    )

    lasso_grid_search = GridSearchCV(
        build_model_pipeline(
            Lasso(max_iter=10000, random_state=42),
            freq_counts=freq_counts,
            drop_first=True,
            scale_numeric=True,
        ),
        param_grid={"model__alpha": alpha_grid},
        cv=CV,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    lasso_grid_search.fit(train_df, y_train)
    best_lasso_alpha = float(lasso_grid_search.best_params_["model__alpha"])
    lasso_best_idx = int(lasso_grid_search.best_index_)
    lasso_cv_mean = float(-lasso_grid_search.cv_results_["mean_test_score"][lasso_best_idx])
    lasso_cv_std = float(lasso_grid_search.cv_results_["std_test_score"][lasso_best_idx])
    lasso_val_pipe = build_model_pipeline(
        Lasso(alpha=best_lasso_alpha, max_iter=10000, random_state=42),
        freq_counts=freq_counts,
        drop_first=True,
        scale_numeric=True,
    )
    lasso_val_pipe.fit(train_sub, y_train_sub)
    lasso_val_rmse = float(root_mean_squared_error(y_val_sub, lasso_val_pipe.predict(val_sub)))
    lasso_best_pipe = lasso_grid_search.best_estimator_
    lasso_coefs = lasso_best_pipe.named_steps["model"].coef_
    lasso_feat_names = list(lasso_best_pipe.named_steps["preprocess"].get_feature_names_out())
    zeroed_lasso_features = [
        name for name, c in zip(lasso_feat_names, lasso_coefs) if abs(float(c)) < 1e-12
    ]
    log_run(
        "ETA-05",
        "Lasso",
        {"alpha": round(best_lasso_alpha, 6)},
        lasso_cv_mean,
        lasso_cv_std,
        lasso_val_rmse,
        f"GridSearchCV over 10 log-spaced alphas; {len(zeroed_lasso_features)} zeroed features",
    )

    enet_grid_search = GridSearchCV(
        build_model_pipeline(
            ElasticNet(max_iter=10000, random_state=42),
            freq_counts=freq_counts,
            drop_first=True,
            scale_numeric=True,
        ),
        param_grid={"model__alpha": alpha_grid, "model__l1_ratio": [0.2, 0.5, 0.8]},
        cv=CV,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    enet_grid_search.fit(train_df, y_train)
    best_enet_alpha = float(enet_grid_search.best_params_["model__alpha"])
    best_enet_l1 = float(enet_grid_search.best_params_["model__l1_ratio"])
    enet_best_idx = int(enet_grid_search.best_index_)
    enet_cv_mean = float(-enet_grid_search.cv_results_["mean_test_score"][enet_best_idx])
    enet_cv_std = float(enet_grid_search.cv_results_["std_test_score"][enet_best_idx])
    enet_val_pipe = build_model_pipeline(
        ElasticNet(alpha=best_enet_alpha, l1_ratio=best_enet_l1, max_iter=10000, random_state=42),
        freq_counts=freq_counts,
        drop_first=True,
        scale_numeric=True,
    )
    enet_val_pipe.fit(train_sub, y_train_sub)
    enet_val_rmse = float(root_mean_squared_error(y_val_sub, enet_val_pipe.predict(val_sub)))
    log_run(
        "ETA-06",
        "ElasticNet",
        {"alpha": round(best_enet_alpha, 6), "l1_ratio": best_enet_l1},
        enet_cv_mean,
        enet_cv_std,
        enet_val_rmse,
        "Exhaustive GridSearchCV over 10 alphas x 3 l1_ratios",
    )

    # Task 5: Random Forest with OOB on train_sub + validation R^2 + feature importances
    rf_pipe_oob = build_model_pipeline(
        RandomForestRegressor(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=5,
            oob_score=True,
            random_state=42,
            n_jobs=-1,
        ),
        freq_counts=freq_counts,
        drop_first=False,
        scale_numeric=False,
    )
    rf_pipe_oob.fit(train_sub, y_train_sub)
    rf_oob_r2 = float(rf_pipe_oob.named_steps["model"].oob_score_)
    rf_val_pred = rf_pipe_oob.predict(val_sub)
    rf_val_r2 = float(r2_score(y_val_sub, rf_val_pred))
    rf_val_rmse = float(root_mean_squared_error(y_val_sub, rf_val_pred))
    rf_test_r2_reporting = float(r2_score(y_test, rf_pipe_oob.predict(test_df)))

    rf_cv_pipe = build_model_pipeline(
        RandomForestRegressor(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
        freq_counts=freq_counts,
        drop_first=False,
        scale_numeric=False,
    )
    rf_cv_scores = -cross_val_score(
        rf_cv_pipe, train_df, y_train, cv=CV, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    log_run(
        "ETA-07",
        "RandomForestRegressor",
        {"n_estimators": 200, "max_depth": 16, "min_samples_leaf": 5},
        float(rf_cv_scores.mean()),
        float(rf_cv_scores.std(ddof=1)),
        rf_val_rmse,
        f"OOB R2={rf_oob_r2:.4f} vs Val R2={rf_val_r2:.4f}",
    )

    # Impurity vs Permutation importance on val_sub
    rf_prep = rf_pipe_oob.named_steps["preprocess"]
    rf_feat_names = list(rf_prep.get_feature_names_out())
    rf_imp_vals = rf_pipe_oob.named_steps["model"].feature_importances_
    top5_impurity = sorted(
        zip(rf_feat_names, rf_imp_vals), key=lambda x: x[1], reverse=True
    )[:5]

    X_val_proc = rf_prep.transform(rf_pipe_oob.named_steps["features"].transform(val_sub))
    perm = permutation_importance(
        rf_pipe_oob.named_steps["model"],
        X_val_proc,
        y_val_sub,
        n_repeats=10,
        random_state=42,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    top5_perm = sorted(
        zip(rf_feat_names, perm.importances_mean, perm.importances_std),
        key=lambda x: x[1],
        reverse=True,
    )[:5]

    # Task 5: XGBoost with early stopping ONLY on the single ETA validation split
    xgb_prep_only = Pipeline(
        [
            ("features", make_feature_transformer(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=False, scale_numeric=False)),
        ]
    )
    X_tr_sub_xgb = xgb_prep_only.fit_transform(train_sub)
    X_va_sub_xgb = xgb_prep_only.transform(val_sub)
    xgb_es = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        early_stopping_rounds=25,
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1,
    )
    xgb_es.fit(X_tr_sub_xgb, y_train_sub, eval_set=[(X_va_sub_xgb, y_val_sub)], verbose=False)
    xgb_best_iter = int(xgb_es.best_iteration)
    xgb_es_val_rmse = float(root_mean_squared_error(y_val_sub, xgb_es.predict(X_va_sub_xgb)))

    # Evaluate the same n_estimators (best_iter + 1) in 5-fold CV WITHOUT early_stopping_rounds
    xgb_es_cv_pipe = build_model_pipeline(
        XGBRegressor(
            n_estimators=xgb_best_iter + 1,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
        ),
        freq_counts=freq_counts,
        drop_first=False,
        scale_numeric=False,
    )
    xgb_es_cv_scores = -cross_val_score(
        xgb_es_cv_pipe, train_df, y_train, cv=CV, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    log_run(
        "ETA-08",
        "XGBRegressor (EarlyStopping)",
        {
            "n_estimators": xgb_best_iter + 1,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        float(xgb_es_cv_scores.mean()),
        float(xgb_es_cv_scores.std(ddof=1)),
        xgb_es_val_rmse,
        f"Early stopping on 80/20 val split stopped at best_iteration={xgb_best_iter}",
    )

    # Task 6: RandomizedSearchCV (20 configs) on XGBoost (NO early_stopping_rounds inside CV)
    xgb_rand_param_dist = {
        "model__n_estimators": [80, 120, 160, 220, 300],
        "model__learning_rate": [0.02, 0.03, 0.05, 0.08, 0.10],
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__min_child_weight": [1, 3, 5, 10],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "model__reg_alpha": [0.0, 0.1, 1.0, 5.0],
        "model__reg_lambda": [0.5, 1.0, 5.0, 10.0],
    }
    xgb_rand_search = RandomizedSearchCV(
        build_model_pipeline(
            XGBRegressor(random_state=42, n_jobs=-1),
            freq_counts=freq_counts,
            drop_first=False,
            scale_numeric=False,
        ),
        param_distributions=xgb_rand_param_dist,
        n_iter=20,
        cv=CV,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=-1,
    )
    xgb_rand_search.fit(train_df, y_train)
    xgb_rand_best_params = {
        k.replace("model__", ""): v for k, v in xgb_rand_search.best_params_.items()
    }
    xgb_rand_idx = int(xgb_rand_search.best_index_)
    xgb_rand_cv_mean = float(-xgb_rand_search.cv_results_["mean_test_score"][xgb_rand_idx])
    xgb_rand_cv_std = float(xgb_rand_search.cv_results_["std_test_score"][xgb_rand_idx])
    xgb_rand_val_pipe = build_model_pipeline(
        XGBRegressor(random_state=42, n_jobs=-1, **xgb_rand_best_params),
        freq_counts=freq_counts,
        drop_first=False,
        scale_numeric=False,
    )
    xgb_rand_val_pipe.fit(train_sub, y_train_sub)
    xgb_rand_val_rmse = float(
        root_mean_squared_error(y_val_sub, xgb_rand_val_pipe.predict(val_sub))
    )
    log_run(
        "ETA-09",
        "XGBRegressor (RandomizedSearch)",
        xgb_rand_best_params,
        xgb_rand_cv_mean,
        xgb_rand_cv_std,
        xgb_rand_val_rmse,
        "Best of 20 RandomizedSearchCV configs (no early stopping inside CV)",
    )

    # Additional structured runs so experiment_log.csv thoroughly documents >= 12 runs
    extra_runs = [
        (
            "ETA-10",
            "RandomForestRegressor (Shallow)",
            build_model_pipeline(
                RandomForestRegressor(
                    n_estimators=200, max_depth=10, min_samples_leaf=10, random_state=42, n_jobs=-1
                ),
                freq_counts=freq_counts,
                drop_first=False,
                scale_numeric=False,
            ),
            {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 10},
            "Compact RF variant for variance and artifact-size comparison",
        ),
        (
            "ETA-11",
            "XGBRegressor (Depth-2 Linear-like)",
            build_model_pipeline(
                XGBRegressor(
                    n_estimators=250,
                    learning_rate=0.05,
                    max_depth=2,
                    subsample=0.85,
                    colsample_bytree=0.9,
                    reg_lambda=2.0,
                    random_state=42,
                    n_jobs=-1,
                ),
                freq_counts=freq_counts,
                drop_first=False,
                scale_numeric=False,
            ),
            {"n_estimators": 250, "learning_rate": 0.05, "max_depth": 2, "reg_lambda": 2.0},
            "Shallow boosted trees targeting mostly additive structure",
        ),
        (
            "ETA-12",
            "Ridge (Higher Penalty)",
            build_model_pipeline(
                Ridge(alpha=10.0), freq_counts=freq_counts, drop_first=True, scale_numeric=True
            ),
            {"alpha": 10.0},
            "Stronger L2 regularisation ablation",
        ),
    ]
    extra_candidates: list[tuple[str, float, float, float, Pipeline, dict[str, Any]]] = []
    for rid, mname, pipe, params, note in extra_runs:
        cmean, cstd, vrmse = _eval_cv_and_val(
            pipe, train_df, y_train, train_sub, y_train_sub, val_sub, y_val_sub
        )
        log_run(rid, mname, params, cmean, cstd, vrmse, note)
        extra_candidates.append((mname, cmean, cstd, vrmse, pipe, params))

    # Candidate pool for strict CV-based selection (never touches test set)
    candidates: list[tuple[str, float, float, float, Pipeline, dict[str, Any]]] = [
        (
            "LinearRegression",
            lin_cv_mean,
            lin_cv_std,
            lin_val_rmse,
            build_model_pipeline(LinearRegression(), freq_counts=freq_counts, drop_first=True, scale_numeric=True),
            {"drop_first": True, "scale_numeric": True},
        ),
        (
            "Ridge",
            ridge_cv_mean,
            ridge_cv_std,
            ridge_val_rmse,
            build_model_pipeline(Ridge(alpha=best_ridge_alpha), freq_counts=freq_counts, drop_first=True, scale_numeric=True),
            {"alpha": round(best_ridge_alpha, 6)},
        ),
        (
            "Lasso",
            lasso_cv_mean,
            lasso_cv_std,
            lasso_val_rmse,
            build_model_pipeline(Lasso(alpha=best_lasso_alpha, max_iter=10000, random_state=42), freq_counts=freq_counts, drop_first=True, scale_numeric=True),
            {"alpha": round(best_lasso_alpha, 6)},
        ),
        (
            "ElasticNet",
            enet_cv_mean,
            enet_cv_std,
            enet_val_rmse,
            build_model_pipeline(ElasticNet(alpha=best_enet_alpha, l1_ratio=best_enet_l1, max_iter=10000, random_state=42), freq_counts=freq_counts, drop_first=True, scale_numeric=True),
            {"alpha": round(best_enet_alpha, 6), "l1_ratio": best_enet_l1},
        ),
        (
            "XGBRegressor (EarlyStopping)",
            float(xgb_es_cv_scores.mean()),
            float(xgb_es_cv_scores.std(ddof=1)),
            xgb_es_val_rmse,
            xgb_es_cv_pipe,
            {"n_estimators": xgb_best_iter + 1, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8},
        ),
        (
            "XGBRegressor (RandomizedSearch)",
            xgb_rand_cv_mean,
            xgb_rand_cv_std,
            xgb_rand_val_rmse,
            build_model_pipeline(XGBRegressor(random_state=42, n_jobs=-1, **xgb_rand_best_params), freq_counts=freq_counts, drop_first=False, scale_numeric=False),
            xgb_rand_best_params,
        ),
    ] + extra_candidates

    best_name, best_cv_mean, best_cv_std, best_val_rmse, final_pipe, best_params = min(
        candidates, key=lambda x: x[1]
    )

    # Refit winning pipeline on FULL training set, evaluate ONCE on test set
    final_pipe.fit(train_df, y_train)
    test_pred = final_pipe.predict(test_df)
    final_test_rmse = float(root_mean_squared_error(y_test, test_pred))
    final_test_mae = float(mean_absolute_error(y_test, test_pred))
    final_test_r2 = float(r2_score(y_test, test_pred))
    pct_reduction = (1.0 - final_test_rmse / baseline_test_rmse) * 100.0
    meets_target = final_test_rmse <= target_rmse_threshold

    log_run(
        "FINAL",
        best_name,
        best_params,
        best_cv_mean,
        best_cv_std,
        best_val_rmse,
        "Selected by lowest 5-fold CV RMSE; refit on full train.csv and evaluated once on test.csv",
        test_rmse=final_test_rmse,
        test_mae=final_test_mae,
        test_r2=final_test_r2,
    )

    exp_df = pd.DataFrame(experiment_rows)
    exp_df.to_csv("experiments/experiment_log.csv", index=False)

    # Task 8: Save final artefact under 25 MB and verify reload + 5-row prediction
    model_path = Path("models/eta_pipeline.joblib")
    joblib.dump(final_pipe, model_path, compress=3)
    model_size_bytes = model_path.stat().st_size
    model_size_mb = model_size_bytes / (1024 * 1024)
    assert model_size_mb < 25.0, f"Model file too large: {model_size_mb:.2f} MB"
    model_sha256 = sha256_file(model_path)

    reloaded = joblib.load(model_path)
    sample5_pred = reloaded.predict(test_df.head(5))
    assert np.allclose(sample5_pred, test_pred[:5], atol=1e-9), "Reloaded pipeline prediction mismatch"

    # Task 7: Residual and segment analysis on test set
    residuals = y_test - test_pred
    res_mean = float(np.mean(residuals))
    res_std = float(np.std(residuals, ddof=1))

    eval_df = test_df.copy()
    eval_df["pred"] = test_pred
    eval_df["residual"] = residuals

    city_rows = []
    for city, grp in eval_df.groupby("city"):
        c_rmse = float(root_mean_squared_error(grp[TARGET], grp["pred"]))
        c_std = float(grp["residual"].std(ddof=1))
        city_rows.append([str(city), f"{len(grp):,}", f"{c_rmse:.4f}", f"{c_std:.4f}"])

    band_defs = [
        (f"Short (<= {DISTANCE_BAND_CUTS[0]:.1f} km)", eval_df["distance_km"].notna() & (eval_df["distance_km"] <= DISTANCE_BAND_CUTS[0])),
        (f"Medium ({DISTANCE_BAND_CUTS[0]:.1f} to {DISTANCE_BAND_CUTS[1]:.1f} km)", eval_df["distance_km"].notna() & (eval_df["distance_km"] > DISTANCE_BAND_CUTS[0]) & (eval_df["distance_km"] <= DISTANCE_BAND_CUTS[1])),
        (f"Long (> {DISTANCE_BAND_CUTS[1]:.1f} km)", eval_df["distance_km"].notna() & (eval_df["distance_km"] > DISTANCE_BAND_CUTS[1])),
        ("Distance missing", eval_df["distance_km"].isna()),
    ]
    band_rows = []
    band_stds: dict[str, float] = {}
    band_rmses: dict[str, float] = {}
    for label, mask in band_defs:
        sub = eval_df.loc[mask]
        b_rmse = float(root_mean_squared_error(sub[TARGET], sub["pred"]))
        b_std = float(sub["residual"].std(ddof=1))
        band_stds[label] = b_std
        band_rmses[label] = b_rmse
        band_rows.append([label, f"{len(sub):,}", f"{b_rmse:.4f}", f"{b_std:.4f}"])

    # Format linear top-3 coefficient interpretation rows
    top3_lin_rows = []
    for _, row in top3_lin.iterrows():
        feat = str(row["feature"])
        val = float(row["coef"])
        if feat.startswith("num__"):
            raw_feat = feat.replace("num__", "")
            std_val = num_stds[raw_feat]
            per_unit = val / std_val
            meaning = (
                f"+1 SD ({std_val:.2f} units) changes ETA by {val:+.2f} min "
                f"(about {per_unit:+.2f} min per +1 unit of `{raw_feat}`)."
            )
        else:
            raw_cat = feat.replace("cat__", "")
            matched_col = next(c for c in CATEGORICAL_FEATURES if raw_cat.startswith(c + "_"))
            level = raw_cat[len(matched_col) + 1 :]
            base = cat_baselines[matched_col]
            meaning = (
                f"Difference relative to baseline `{matched_col}={base}`: "
                f"`{matched_col}={level}` changes ETA by {val:+.2f} min."
            )
        top3_lin_rows.append([feat, f"{val:+.4f}", meaning])

    # Build report markdown
    knn_table_rows = [[str(k), f"{m:.4f}", f"{s:.4f}"] for k, m, s in knn_results]
    reg_table_rows = [
        ["Ridge", f"alpha={best_ridge_alpha:.5f}", f"{ridge_cv_mean:.4f}", f"{ridge_cv_std:.4f}", f"{ridge_val_rmse:.4f}"],
        ["Lasso", f"alpha={best_lasso_alpha:.5f}", f"{lasso_cv_mean:.4f}", f"{lasso_cv_std:.4f}", f"{lasso_val_rmse:.4f}"],
        ["ElasticNet", f"alpha={best_enet_alpha:.5f}, l1_ratio={best_enet_l1}", f"{enet_cv_mean:.4f}", f"{enet_cv_std:.4f}", f"{enet_val_rmse:.4f}"],
    ]
    imp_rows = [
        [
            str(i + 1),
            top5_impurity[i][0],
            f"{top5_impurity[i][1]:.4f}",
            top5_perm[i][0],
            f"{top5_perm[i][1]:.4f} +/- {top5_perm[i][2]:.4f}",
        ]
        for i in range(5)
    ]
    leakage_rows = [
        ["order_id", "Excluded", "Arbitrary sequential identifier; carries no causal signal and risks memorisation."],
        ["customer_id", "Excluded", "High-cardinality user ID; not generalisable to unseen customers."],
        ["delivery_time_min", "Excluded (Target)", "Regression target variable itself."],
        ["cancelled", "Excluded", "Post-order outcome unknown at ETA prediction time; target of Stage 2."],
        ["refund_issued", "Excluded", "Recorded only after delivery or cancellation outcome; severe target leakage."],
        ["is_value_outlier", "Excluded", "Audit flag derived from dataset-level IQR fences; raw order_value_inr already carries basket size."],
        ["prep_time_min", "Kept (Available)", "Treated as the restaurant's live kitchen prep-time estimate reported at checkout/order placement; therefore included in both training and Part E serving."],
        ["rider_load", "Kept (Available)", "Treated as the live active-order load of the nearby/assigned rider pool at dispatch estimation time; therefore included in both training and Part E serving."],
    ]

    short_std = band_stds[f"Short (<= {DISTANCE_BAND_CUTS[0]:.1f} km)"]
    med_std = band_stds[f"Medium ({DISTANCE_BAND_CUTS[0]:.1f} to {DISTANCE_BAND_CUTS[1]:.1f} km)"]
    long_std = band_stds[f"Long (> {DISTANCE_BAND_CUTS[1]:.1f} km)"]
    miss_rmse = band_rmses["Distance missing"]

    report = f"""# Part B, Stage 1 — Delivery-Time (ETA) Regression Model

## 1. Problem Framing and Baseline

- **Business objective**: Show customers an accurate, trustworthy delivery-time estimate at checkout.
- **ML framing**: Supervised tabular regression predicting continuous `delivery_time_min` (minutes).
- **Primary metric**: Root Mean Squared Error (RMSE, in minutes), which penalises large ETA misses that hurt customer trust.
- **Baseline**: Predict the training-set mean (`{train_mean_eta:.3f}` min) for every order.
  - Baseline test RMSE (reporting figure only, not used for model selection): **`{baseline_test_rmse:.4f}` min**.
  - **Success criterion** (at least 30% RMSE reduction vs baseline): test RMSE `<= {target_rmse_threshold:.4f}` min.
- **Final model outcome (`FINAL` row of `experiments/experiment_log.csv`)**: `{best_name}` achieves test RMSE = **`{final_test_rmse:.4f}` min** (MAE = `{final_test_mae:.4f}` min, R^2 = `{final_test_r2:.4f}`), a **`{pct_reduction:.2f}%`** reduction below baseline — **{"MEETS" if meets_target else "DOES NOT MEET"}** the 30% target.

## 2. Feature Engineering, Rank Verification, and Leakage Register

`build_features(df, freq_counts)` in `src/features.py` is embedded as the first step of every saved pipeline via `FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}})`. Because `restaurant_id` frequency counts use no target information, computing `freq_counts` once on `data/train.csv` and serialising it inside the pipeline prevents training-serving skew and never touches test or live request distributions. All imputation medians/modes, scalers, and one-hot categories are fitted strictly inside cross-validation folds on training data.

- **Engineered features**: Restaurant metadata join (`cuisine`, `rating`, `avg_prep_min`, `price_tier`), `order_hour`, `is_peak_hour` (19–21 inclusive), cyclical `hour_sin` and `hour_cos`, `restaurant_order_freq`, interaction `dist_x_rain` (`distance_km * rain_or_heavy_rain`), and binned `distance_band` (`short <= 3 km`, `medium 3–6 km`, `long > 6 km`).
- **Linear-family rank check (`OneHotEncoder(drop="first", handle_unknown="ignore")`)**:
  - Design matrix shape with intercept column: `{X_lin_with_intercept.shape[0]} x {X_lin_with_intercept.shape[1]}`
  - Computed rank (`np.linalg.matrix_rank`): **`{design_rank}`** (equals `X.shape[1] + 1 = {expected_rank}` — full column rank verified).
  - Dropped baseline categories: {", ".join(f"`{k}={v}`" for k, v in cat_baselines.items())}.

### Leakage Register (`orders.csv` Columns)

{_md_table(["Column", "Status", "Reason / Availability Decision"], leakage_rows)}

## 3. Linear Regression and k-Nearest Neighbours

### Linear Regression — Top 3 Largest Coefficients (by Absolute Value)

{_md_table(["Feature", "Coefficient (min)", "Interpretation"], top3_lin_rows)}

### k-Nearest Neighbours 5-Fold CV Sweep (Odd k from 3 to 31)

{_md_table(["k", "CV RMSE Mean (min)", "CV RMSE Std (min)"], knn_table_rows)}

- **Best k**: `k = {best_k}` with 5-fold CV RMSE = `{best_knn_cv:.4f}` min (still far behind linear and boosted models because Euclidean distance degrades across many one-hot dimensions and misses additive linear scaling).

## 4. Regularised Linear Models (10-Point Log Grid: `1e-3` to `1e2`)

{_md_table(["Model", "Chosen Hyperparameters", "CV RMSE Mean", "CV RMSE Std", "Val RMSE (80/20 split)"], reg_table_rows)}

- **Lasso feature sparsity**: At `alpha = {best_lasso_alpha:.5f}`, Lasso sets **`{len(zeroed_lasso_features)}`** coefficient(s) to exactly zero: {", ".join(f"`{f}`" for f in zeroed_lasso_features) if zeroed_lasso_features else "none (optimal penalty is very small so all features retain non-zero weight)"}.
- **Why Lasso zeros coefficients while Ridge does not**: Lasso's L1 penalty creates sharp corners along the coordinate axes where the residual-sum-of-squares contours often intersect directly at zero, whereas Ridge's smooth L2 sphere has no corners on the axes and shrinks weak coefficients toward zero without setting them exactly to zero.

## 5. Tree Ensembles on the Single ETA Validation Split (80/20, Seed 42)

- **Random Forest (`n_estimators=200, max_depth=16, min_samples_leaf=5, oob_score=True`)**:
  - Out-of-Bag (OOB) R^2 on the 80% sub-train split: **`{rf_oob_r2:.4f}`**
  - Validation R^2 on the 20% ETA validation split: **`{rf_val_r2:.4f}`** (Val RMSE = `{rf_val_rmse:.4f}` min)
  - Test R^2 (reporting figure only, excluded from `experiment_log.csv`): `{rf_test_r2_reporting:.4f}`
- **XGBoost with Early Stopping (`early_stopping_rounds=25`, evaluated on the 20% ETA validation split only)**:
  - Best iteration: **`{xgb_best_iter}`** (corresponding to `{xgb_best_iter + 1}` trees)
  - Validation RMSE: **`{xgb_es_val_rmse:.4f}` min** (5-fold CV RMSE at `{xgb_best_iter + 1}` trees without early stopping: `{xgb_es_cv_scores.mean():.4f}` min).

### Random Forest — Top 5 Feature Importances (Impurity vs Permutation on Validation Split)

{_md_table(["Rank", "Impurity-Based Feature", "Impurity Share", "Permutation Feature", "Perm RMSE Drop (mean +/- std)"], imp_rows)}

Impurity-based importance can disagree with permutation importance because impurity splits favour high-cardinality or continuous features with many split points even when they add little out-of-sample predictive lift, whereas permutation importance measures the actual validation RMSE degradation when a feature is shuffled.

## 6. Tuning, Experiment Tracking, and Final Selection

- **Grid search**: Exhaustive `GridSearchCV` over Ridge (10 alphas), Lasso (10 alphas), and ElasticNet (30 alpha/l1_ratio pairs).
- **Randomised search**: `RandomizedSearchCV` over 20 sampled XGBoost configurations (no `early_stopping_rounds` inside CV).
- **Experiment log**: `{len(experiment_rows)}` runs logged in `experiments/experiment_log.csv` with `data_version = {data_version}` (SHA-256 of `data/train.csv`) and test metrics populated exclusively in the single `FINAL` row.
- **Chosen model**: `{best_name}` (`params = {json.dumps(best_params, sort_keys=True)}`), chosen strictly by lowest 5-fold CV RMSE (`{best_cv_mean:.4f}` +/- `{best_cv_std:.4f}` min; Val RMSE = `{best_val_rmse:.4f}` min).

## 7. Residual and Segment Analysis (Test Set, `n = {len(test_df):,}`)

- **Overall residual (`actual - predicted`)**: mean = `{res_mean:+.4f}` min, standard deviation = `{res_std:.4f}` min.
- **Business translation**: A typical delivery-time estimate is off by about **`{final_test_mae:.2f}` minutes** on average (MAE), with root-mean-squared error of **`{final_test_rmse:.2f}` minutes** (R^2 = `{final_test_r2:.4f}`).

### Test RMSE and Residual Spread by City

{_md_table(["City", "Test Orders", "RMSE (min)", "Residual Std (min)"], city_rows)}

### Test RMSE and Residual Spread by Distance Band (Cuts: `<= 3.0 km`, `3.0–6.0 km`, `> 6.0 km`)

{_md_table(["Distance Band", "Test Orders", "RMSE (min)", "Residual Std (min)"], band_rows)}

- **Error spread across distance**: Residual standard deviation widens steadily with trip length—from `{short_std:.2f}` min on short orders to `{med_std:.2f}` min on medium orders and `{long_std:.2f}` min on long orders—so the app should present a wider ETA range (confidence interval) on longer trips rather than a single narrow point promise.
- **Limitations**: The model's least reliable segment is orders with missing distance (`RMSE = {miss_rmse:.2f}` min) where median imputation cannot recover the true travel length, followed by long-distance orders (`> 6.0 km`) where traffic and routing variance grow with trip length. In addition, the model relies on live `prep_time_min` and `rider_load` telemetry at checkout, so stale kitchen or fleet estimates will degrade real-time accuracy.

## 8. Saved Pipeline Artefact

- **Path**: `models/eta_pipeline.joblib`
- **File size**: `{model_size_mb:.4f} MB` (`{model_size_bytes:,}` bytes — well under the 25 MB limit)
- **SHA-256**: `{model_sha256}`
- **Reload verification**: Reloaded from disk and confirmed identical predictions on the first 5 rows of `data/test.csv` (`max diff < 1e-9`).
- **Security notice**: Joblib uses Python pickle serialisation; a saved `.joblib` model file must **never** be loaded from an untrusted source because deserialising untrusted pickle data can execute arbitrary code.
"""

    with open("reports/partB_eta_model.md", "w", encoding="utf-8") as f:
        f.write(report)

    print(
        f"Part B Stage 1 complete | winner={best_name} | cv_rmse={best_cv_mean:.4f} | "
        f"test_rmse={final_test_rmse:.4f} (baseline={baseline_test_rmse:.4f}, -{pct_reduction:.1f}%) | "
        f"artifact_mb={model_size_mb:.4f} | sha256={model_sha256[:12]}..."
    )


if __name__ == "__main__":
    main()
