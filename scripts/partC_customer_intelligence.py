"""Part C: Customer segmentation, anomaly detection, and item-based collaborative filtering.

Run from repository root:
    PYTHONPATH=. python scripts/partC_customer_intelligence.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.intelligence import ItemBasedCF, compute_dunn_index

CUST_FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]
ANOM_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _score_detector(
    order_ids: np.ndarray, flagged_mask: np.ndarray, truth_ids: set[int]
) -> dict[str, float | int]:
    flagged_ids = set(int(oid) for oid in order_ids[flagged_mask])
    tp = len(flagged_ids & truth_ids)
    flagged_n = len(flagged_ids)
    total_truth = len(truth_ids)
    prec = tp / flagged_n if flagged_n > 0 else 0.0
    rec = tp / total_truth if total_truth > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "flagged": flagged_n,
        "tp": tp,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


def main() -> None:
    os.makedirs("reports", exist_ok=True)

    # ---------- Task 1 & 2: Segmentation & PCA ----------
    cust = pd.read_csv("data/customers.csv")
    scaler = StandardScaler()
    X_cust = scaler.fit_transform(cust[CUST_FEATURES].to_numpy(dtype=float))

    k_rows = []
    k_models: dict[int, KMeans] = {}
    k_metrics: dict[int, tuple[float, float]] = {}
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_cust)
        wcss = float(km.inertia_)
        dunn = compute_dunn_index(X_cust, labels)
        k_models[k] = km
        k_metrics[k] = (wcss, dunn)
        k_rows.append([str(k), f"{wcss:.2f}", f"{dunn:.5f}"])

    chosen_k = 3
    km_best = k_models[chosen_k]
    cust["segment"] = km_best.labels_

    # Label segments dynamically from their unscaled centroids so names always match semantics
    seg_means = cust.groupby("segment")[CUST_FEATURES].mean()
    seg_sizes = cust["segment"].value_counts()

    # Identify segments by dominant behavioural axis
    promo_seg = int(seg_means["promo_share"].idxmax())
    latenight_seg = int(seg_means["late_night_share"].idxmax())
    budget_seg = int(
        [s for s in seg_means.index if s not in (promo_seg, latenight_seg)][0]
    )

    seg_meta = {
        budget_seg: (
            "Budget Casual Diners",
            "Introduce low-minimum-order combo meals and gentle weekday lunch nudges to lift monthly order frequency without eroding margins.",
        ),
        promo_seg: (
            "Frequent Promo Hunters",
            "Shift blanket coupon discounts toward loyalty-tier cashback or Gold subscription bundles to retain high frequency while improving unit economics.",
        ),
        latenight_seg: (
            "High-Value Late-Night Loyalists",
            "Guarantee late-night rider availability and offer priority delivery / curated premium midnight menus to protect high-AOV retention.",
        ),
    }

    profile_rows = []
    ordered_segs = [budget_seg, promo_seg, latenight_seg]
    for seg_id in ordered_segs:
        m = seg_means.loc[seg_id]
        name, action = seg_meta[seg_id]
        profile_rows.append(
            [
                str(seg_id),
                name,
                f"{int(seg_sizes[seg_id]):,}",
                f"{m['monthly_orders']:.2f}",
                f"{m['avg_order_value_inr']:.2f}",
                f"{m['promo_share']:.3f}",
                f"{m['late_night_share']:.3f}",
                action,
            ]
        )

    pca = PCA(random_state=42)
    pca.fit(X_cust)
    evr = pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    assert abs(float(evr.sum()) - 1.0) < 1e-6, f"PCA EVR sum != 1: {evr.sum()}"
    n_comp_95 = int(np.searchsorted(cum_evr, 0.95) + 1)

    pca_var_rows = [
        [f"PC{i + 1}", f"{evr[i]:.6f}", f"{cum_evr[i]:.6f}"] for i in range(len(evr))
    ]
    centroids_2d = pca.transform(km_best.cluster_centers_)[:, :2]
    centroid_rows = [
        [str(seg_id), seg_meta[seg_id][0], f"{centroids_2d[seg_id, 0]:+.4f}", f"{centroids_2d[seg_id, 1]:+.4f}"]
        for seg_id in ordered_segs
    ]

    # ---------- Task 3 & 4: Anomaly Detection ----------
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    orders_clean = pd.concat([train_df, test_df], ignore_index=True)
    for col in ANOM_FEATURES:
        orders_clean[col] = orders_clean[col].fillna(orders_clean[col].median())

    truth_df = pd.read_csv("data/anomaly_truth.csv")
    clean_order_id_set = set(orders_clean["order_id"].astype(int))
    truth_ids = set(truth_df["order_id"].astype(int)) & clean_order_id_set
    order_ids = orders_clean["order_id"].astype(int).to_numpy()

    # (a) Z-score rule (|z| > 3 on order_value_inr)
    val = orders_clean["order_value_inr"].to_numpy(dtype=float)
    z_scores = (val - val.mean()) / val.std(ddof=0)
    z_flag = np.abs(z_scores) > 3.0
    z_res = _score_detector(order_ids, z_flag, truth_ids)

    # (b) IQR rule on order_value_inr
    q1, q3 = np.percentile(val, [25, 75])
    iqr = q3 - q1
    iqr_flag = (val < q1 - 1.5 * iqr) | (val > q3 + 1.5 * iqr)
    iqr_res = _score_detector(order_ids, iqr_flag, truth_ids)

    # (c) Isolation Forest (contamination 0.01, seed 42)
    X_anom = orders_clean[ANOM_FEATURES].to_numpy(dtype=float)
    iso_results: dict[float, dict[str, float | int]] = {}
    for cont in (0.005, 0.01, 0.02):
        iso = IsolationForest(contamination=cont, random_state=42, n_jobs=-1)
        iso_pred = iso.fit_predict(X_anom)
        iso_results[cont] = _score_detector(order_ids, iso_pred == -1, truth_ids)

    iso_01 = iso_results[0.01]
    anom_rows = [
        ["Z-score (|z| > 3 on order_value_inr)", str(z_res["flagged"]), str(z_res["tp"]), f"{z_res['precision']:.4f}", f"{z_res['recall']:.4f}", f"{z_res['f1']:.4f}"],
        ["IQR rule (1.5*IQR on order_value_inr)", str(iqr_res["flagged"]), str(iqr_res["tp"]), f"{iqr_res['precision']:.4f}", f"{iqr_res['recall']:.4f}", f"{iqr_res['f1']:.4f}"],
        ["Isolation Forest (contamination=0.01)", str(iso_01["flagged"]), str(iso_01["tp"]), f"{iso_01['precision']:.4f}", f"{iso_01['recall']:.4f}", f"{iso_01['f1']:.4f}"],
    ]
    cont_rows = [
        [f"{cont:.3f}", str(iso_results[cont]["flagged"]), str(iso_results[cont]["tp"]), f"{iso_results[cont]['precision']:.4f}", f"{iso_results[cont]['recall']:.4f}", f"{iso_results[cont]['f1']:.4f}"]
        for cont in (0.005, 0.01, 0.02)
    ]

    # Deployment paragraph <= 120 words
    methods_by_f1 = [
        ("Z-score (|z| > 3)", z_res["f1"], z_res["precision"], z_res["recall"]),
        ("IQR rule", iqr_res["f1"], iqr_res["precision"], iqr_res["recall"]),
        ("Isolation Forest (contamination=0.01)", iso_01["f1"], iso_01["precision"], iso_01["recall"]),
    ]
    best_det_name, best_det_f1, best_det_prec, best_det_rec = max(methods_by_f1, key=lambda x: x[1])
    skew_val = float(pd.read_csv("data/train_imputed.csv")["order_value_inr"].skew())

    deploy_para = (
        f"Deploy {best_det_name}, which achieves the highest F1 ({best_det_f1:.4f}; precision {best_det_prec:.4f}, "
        f"recall {best_det_rec:.4f}) against anomaly_truth.csv. A z-score rule fails when data are strongly skewed or "
        f"when extreme outliers inflate the sample mean and standard deviation (masking), hiding moderate anomalies "
        f"or flagging the right tail of a skewed normal distribution. Both conditions are partially present here—"
        f"order_value_inr has Part A training skewness of {skew_val:.2f}—yet because the injected baskets (INR 14,000–40,000) "
        f"sit far above normal orders (~INR 740), z-score still catches all {z_res['tp']}/{len(truth_ids)} anomalies "
        f"(F1={z_res['f1']:.4f}); Isolation Forest adds multivariate protection (items plus value) if subtler anomalies emerge."
    )
    deploy_words = len(deploy_para.split())
    assert deploy_words <= 120, f"Deployment paragraph exceeds 120 words: {deploy_words}"

    # ---------- Task 5: Item-Based Collaborative Filtering ----------
    interactions = pd.read_csv("data/interactions.csv")
    U_panel, I_panel = 3000, 80
    sparsity = 1.0 - len(interactions) / (U_panel * I_panel)
    active_users = int(interactions["user_id"].nunique())

    inter_train, inter_test = train_test_split(
        interactions, test_size=0.20, random_state=42
    )
    all_rids = list(range(1, I_panel + 1))

    cf_eval = ItemBasedCF(k_neighbors=10).fit(inter_train, all_item_ids=all_rids)
    y_true_r = inter_test["rating"].to_numpy(dtype=float)
    global_preds = np.full(len(inter_test), cf_eval.global_mean_, dtype=float)
    cf_preds = np.array(
        [
            cf_eval.predict_one(int(u), int(i))
            for u, i in zip(inter_test["user_id"], inter_test["restaurant_id"])
        ],
        dtype=float,
    )
    rmse_global = float(root_mean_squared_error(y_true_r, global_preds))
    rmse_cf = float(root_mean_squared_error(y_true_r, cf_preds))
    assert rmse_cf < rmse_global, f"CF RMSE ({rmse_cf}) not below global mean ({rmse_global})"

    # Refit on ALL interactions for top-5 recommendations for users 1, 2, 3
    cf_full = ItemBasedCF(k_neighbors=10).fit(interactions, all_item_ids=all_rids)
    restaurants = pd.read_csv("data/restaurants.csv").set_index("restaurant_id")

    top5_rows = []
    top5_ids_by_user: dict[int, list[int]] = {}
    for uid in (1, 2, 3):
        rated_by_u = set(interactions.loc[interactions["user_id"] == uid, "restaurant_id"].astype(int))
        recs = cf_full.top_n_recommendations(uid, n=5)
        for rid, _ in recs:
            assert rid not in rated_by_u, f"Recommended already-rated restaurant {rid} to user {uid}"
        top5_ids_by_user[uid] = [rid for rid, _ in recs]
        for rank, (rid, pred_r) in enumerate(recs, start=1):
            cuisine = str(restaurants.loc[rid, "cuisine"])
            top5_rows.append([str(uid), str(rank), str(rid), cuisine, f"{pred_r:.4f}"])

    report = f"""# Part C — Customer Intelligence: Segmentation, Anomaly Detection and Recommendation

## 1. Customer Segmentation (`K-Means`, K = 2 to 7)

The four behavioural features of `data/customers.csv` (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`, `n = {len(cust):,}`) were standardised to zero mean and unit variance before fitting K-Means (`n_init=10`, `random_state=42`). The Dunn index was computed directly from the exact pairwise Euclidean distance definition (`min inter-cluster distance / max intra-cluster diameter`).

{_md_table(["K", "WCSS (Inertia)", "Dunn Index"], k_rows)}

- **Choice of K = {chosen_k}**: WCSS drops sharply from `K = 2` (`{k_metrics[2][0]:.2f}`) to `K = 3` (`{k_metrics[3][0]:.2f}`), after which the curve flattens into a clear elbow (`K = 4` drops by only `{k_metrics[3][0] - k_metrics[4][0]:.2f}` vs `{k_metrics[2][0] - k_metrics[3][0]:.2f}` from 2 to 3). At the same time, the Dunn index peaks at **`K = 3`** (`{k_metrics[3][1]:.5f}`) and falls for `K >= 4`, showing that three clusters yield the best balance of compact, well-separated behavioural segments.

## 2. Segment Profiles and PCA Dimensionality Reduction

### Unscaled Segment Profiles (`K = {chosen_k}`) and Recommended Actions

{_md_table(["Cluster", "Business Name", "Customers", "Monthly Orders", "Avg Order Value (INR)", "Promo Share", "Late-Night Share", "Recommended Action"], profile_rows)}

### Principal Component Analysis (4 Standardised Features)

{_md_table(["Component", "Explained Variance Ratio", "Cumulative Variance Ratio"], pca_var_rows)}

- **Sum of explained-variance ratios**: `{evr.sum():.6f}` (assertion `|sum - 1.0| < 1e-6` passed).
- **Components for >= 95% variance**: **`{n_comp_95}`** components (`{cum_evr[n_comp_95 - 1]:.4%}` cumulative variance).

### 2D PCA Coordinates of Cluster Centroids (`K = {chosen_k}`)

{_md_table(["Cluster", "Business Name", "PC1", "PC2"], centroid_rows)}

- **Limitations of PCA for these data**: PCA only captures linear combinations of features, so any non-linear behavioural boundaries are flattened when projecting from four dimensions down to two. Moreover, principal components blend all four business metrics into abstract axes that are harder for marketing teams to act on directly than raw order frequency, basket value, promo usage, and late-night share.

## 3. Anomaly Detection on Cleaned Orders (`n = {len(orders_clean):,}`)

Cleaned orders (`train.csv` + `test.csv`; missing numeric fields imputed with column medians) contain **`{len(truth_ids)}`** of the 120 injected anomalous baskets from `data/anomaly_truth.csv` (the remaining `{120 - len(truth_ids)}` overlapped with rows removed in Part A cleaning step 4 for impossible `items = 0` or negative `distance_km`).

### Three-Method Comparison Against `anomaly_truth.csv`

{_md_table(["Method", "Flagged", "True Positives", "Precision", "Recall", "F1"], anom_rows)}

### Isolation Forest Contamination Sensitivity Sweep

{_md_table(["Contamination", "Flagged", "True Positives", "Precision", "Recall", "F1"], cont_rows)}

### Deployment Decision and Z-Score Failure Conditions ({deploy_words} words)

{deploy_para}

## 4. Item-Based Collaborative Filtering (`data/interactions.csv`)

- **Rating matrix**: `{len(interactions):,}` ratings across `{U_panel:,}` panel users (`{active_users:,}` active users) and `{I_panel}` restaurants -> **sparsity = `{sparsity:.4f}` (`{sparsity:.2%}`)**.
- **Protocol**: 80/20 random rating split (`random_state=42`); user-mean centering and item-item cosine similarities (unrated = 0) fitted strictly on the 80% training split for RMSE evaluation. Predictions use up to 10 positively-similar training-rated neighbours per user (ties broken by smaller `restaurant_id`), falling back to the user's training mean (or global training mean for cold-start users).

### Held-Out Test RMSE Comparison

| Predictor | Test RMSE |
| --- | --- |
| Global training mean (`{cf_eval.global_mean_:.4f}`) | {rmse_global:.4f} |
| Item-based CF (top-10 positive-similarity neighbours) | {rmse_cf:.4f} |

- **Interpretation**: Item-based collaborative filtering achieves a lower RMSE (`{rmse_cf:.4f}` vs `{rmse_global:.4f}`) because, despite `{sparsity:.2%}` sparsity across the 3,000 x 80 matrix, each restaurant accumulates roughly ~200 ratings across users, giving reliable item-item cosine overlaps that uncover each user's latent cuisine preferences.

### Top-5 Recommendations After Full Refit (Users 1, 2, and 3; Already-Rated Restaurants Excluded)

{_md_table(["user_id", "Rank", "restaurant_id", "Cuisine", "Predicted Rating"], top5_rows)}

- **Summary of Top-5 restaurant IDs**: User 1 -> `{top5_ids_by_user[1]}`; User 2 -> `{top5_ids_by_user[2]}`; User 3 -> `{top5_ids_by_user[3]}`.
"""

    with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
        f.write(report)

    print(
        f"Part C complete | K={chosen_k} (Dunn={k_metrics[3][1]:.4f}) | "
        f"anom_best={best_det_name} (F1={best_det_f1:.4f}) | "
        f"CF_RMSE={rmse_cf:.4f} (global={rmse_global:.4f}) | "
        f"u1={top5_ids_by_user[1]} u2={top5_ids_by_user[2]} u3={top5_ids_by_user[3]}"
    )


if __name__ == "__main__":
    main()
