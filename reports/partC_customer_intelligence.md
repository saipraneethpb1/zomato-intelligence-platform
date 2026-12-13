# Part C — Customer Intelligence: Segmentation, Anomaly Detection and Recommendation

## 1. Customer Segmentation (`K-Means`, K = 2 to 7)

The four behavioural features of `data/customers.csv` (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`, `n = 1,800`) were standardised to zero mean and unit variance before fitting K-Means (`n_init=10`, `random_state=42`). The Dunn index was computed directly from the exact pairwise Euclidean distance definition (`min inter-cluster distance / max intra-cluster diameter`).

| K | WCSS (Inertia) | Dunn Index |
| --- | --- | --- |
| 2 | 3587.04 | 0.17405 |
| 3 | 900.64 | 0.33418 |
| 4 | 811.79 | 0.01084 |
| 5 | 741.75 | 0.01377 |
| 6 | 702.15 | 0.02817 |
| 7 | 667.21 | 0.02817 |

- **Choice of K = 3**: WCSS drops sharply from `K = 2` (`3587.04`) to `K = 3` (`900.64`), after which the curve flattens into a clear elbow (`K = 4` drops by only `88.85` vs `2686.40` from 2 to 3). At the same time, the Dunn index peaks at **`K = 3`** (`0.33418`) and falls for `K >= 4`, showing that three clusters yield the best balance of compact, well-separated behavioural segments.

## 2. Segment Profiles and PCA Dimensionality Reduction

### Unscaled Segment Profiles (`K = 3`) and Recommended Actions

| Cluster | Business Name | Customers | Monthly Orders | Avg Order Value (INR) | Promo Share | Late-Night Share | Recommended Action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Budget Casual Diners | 842 | 3.06 | 280.62 | 0.101 | 0.054 | Introduce low-minimum-order combo meals and gentle weekday lunch nudges to lift monthly order frequency without eroding margins. |
| 2 | Frequent Promo Hunters | 620 | 9.01 | 421.31 | 0.451 | 0.097 | Shift blanket coupon discounts toward loyalty-tier cashback or Gold subscription bundles to retain high frequency while improving unit economics. |
| 0 | High-Value Late-Night Loyalists | 338 | 5.08 | 647.27 | 0.150 | 0.402 | Guarantee late-night rider availability and offer priority delivery / curated premium midnight menus to protect high-AOV retention. |

### Principal Component Analysis (4 Standardised Features)

| Component | Explained Variance Ratio | Cumulative Variance Ratio |
| --- | --- | --- |
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

- **Sum of explained-variance ratios**: `1.000000` (assertion `|sum - 1.0| < 1e-6` passed).
- **Components for >= 95% variance**: **`3`** components (`97.2378%` cumulative variance).

### 2D PCA Coordinates of Cluster Centroids (`K = 3`)

| Cluster | Business Name | PC1 | PC2 |
| --- | --- | --- | --- |
| 1 | Budget Casual Diners | -1.5106 | +0.0398 |
| 2 | Frequent Promo Hunters | +1.2697 | -1.2700 |
| 0 | High-Value Late-Night Loyalists | +1.4340 | +2.2305 |

- **Limitations of PCA for these data**: PCA only captures linear combinations of features, so any non-linear behavioural boundaries are flattened when projecting from four dimensions down to two. Moreover, principal components blend all four business metrics into abstract axes that are harder for marketing teams to act on directly than raw order frequency, basket value, promo usage, and late-night share.

## 3. Anomaly Detection on Cleaned Orders (`n = 11,960`)

Cleaned orders (`train.csv` + `test.csv`; missing numeric fields imputed with column medians) contain **`120`** of the 120 injected anomalous baskets from `data/anomaly_truth.csv` (the remaining `0` overlapped with rows removed in Part A cleaning step 4 for impossible `items = 0` or negative `distance_km`).

### Three-Method Comparison Against `anomaly_truth.csv`

| Method | Flagged | True Positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Z-score (|z| > 3 on order_value_inr) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule (1.5*IQR on order_value_inr) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest (contamination=0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

### Isolation Forest Contamination Sensitivity Sweep

| Contamination | Flagged | True Positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.010 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.020 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

### Deployment Decision and Z-Score Failure Conditions (96 words)

Deploy Z-score (|z| > 3), which achieves the highest F1 (1.0000; precision 1.0000, recall 1.0000) against anomaly_truth.csv. A z-score rule fails when data are strongly skewed or when extreme outliers inflate the sample mean and standard deviation (masking), hiding moderate anomalies or flagging the right tail of a skewed normal distribution. Both conditions are partially present here—order_value_inr has Part A training skewness of 10.58—yet because the injected baskets (INR 14,000–40,000) sit far above normal orders (~INR 740), z-score still catches all 120/120 anomalies (F1=1.0000); Isolation Forest adds multivariate protection (items plus value) if subtler anomalies emerge.

## 4. Item-Based Collaborative Filtering (`data/interactions.csv`)

- **Rating matrix**: `19,694` ratings across `3,000` panel users (`2,996` active users) and `80` restaurants -> **sparsity = `0.9179` (`91.79%`)**.
- **Protocol**: 80/20 random rating split (`random_state=42`); user-mean centering and item-item cosine similarities (unrated = 0) fitted strictly on the 80% training split for RMSE evaluation. Predictions use up to 10 positively-similar training-rated neighbours per user (ties broken by smaller `restaurant_id`), falling back to the user's training mean (or global training mean for cold-start users).

### Held-Out Test RMSE Comparison

| Predictor | Test RMSE |
| --- | --- |
| Global training mean (`2.9384`) | 1.1751 |
| Item-based CF (top-10 positive-similarity neighbours) | 1.0055 |

- **Interpretation**: Item-based collaborative filtering achieves a lower RMSE (`1.0055` vs `1.1751`) because, despite `91.79%` sparsity across the 3,000 x 80 matrix, each restaurant accumulates roughly ~200 ratings across users, giving reliable item-item cosine overlaps that uncover each user's latent cuisine preferences.

### Top-5 Recommendations After Full Refit (Users 1, 2, and 3; Already-Rated Restaurants Excluded)

| user_id | Rank | restaurant_id | Cuisine | Predicted Rating |
| --- | --- | --- | --- | --- |
| 1 | 1 | 71 | Chinese | 2.4691 |
| 1 | 2 | 58 | Chinese | 2.3439 |
| 1 | 3 | 56 | Biryani | 2.2886 |
| 1 | 4 | 46 | Biryani | 2.2824 |
| 1 | 5 | 6 | Chinese | 2.2787 |
| 2 | 1 | 42 | Biryani | 4.7815 |
| 2 | 2 | 68 | Biryani | 4.7236 |
| 2 | 3 | 10 | Chinese | 4.6988 |
| 2 | 4 | 8 | Chinese | 4.6801 |
| 2 | 5 | 59 | Biryani | 4.6446 |
| 3 | 1 | 1 | Desserts | 4.0000 |
| 3 | 2 | 11 | Pizza | 4.0000 |
| 3 | 3 | 12 | Pizza | 4.0000 |
| 3 | 4 | 13 | Pizza | 4.0000 |
| 3 | 5 | 14 | Desserts | 4.0000 |

- **Summary of Top-5 restaurant IDs**: User 1 -> `[71, 58, 56, 46, 6]`; User 2 -> `[42, 68, 10, 8, 59]`; User 3 -> `[1, 11, 12, 13, 14]`.
