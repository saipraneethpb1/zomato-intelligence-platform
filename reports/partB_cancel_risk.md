# Part B, Stage 2 — Cancellation-Risk Classifier

## 1. Framing and Class-Imbalance Diagnostics

- **Positive class**: `cancelled = 1` (order cancelled before delivery).
- **Class counts**:
  - Training set (`n = 9,568`): `626` cancelled (`6.5426%`), `8,942` completed (`93.4574%`).
  - Test set (`n = 2,392`): `157` cancelled (`6.5635%`), `2,235` completed (`93.4365%`).
- **Baselines**:
  - "Never cancelled" dummy classifier accuracy: `0.9346` (train), **`0.9344`** (test).
  - No-skill classifier Precision-Recall AUC (equals positive rate): `0.0654` (train), **`0.0656`** (test).
- **Why PR-AUC over Accuracy and ROC-AUC**: Because ~93.5% of orders are not cancelled, a trivial model that never flags an order achieves ~93.5% accuracy while catching zero cancellations, and ROC-AUC can look deceptively high because massive true-negative counts keep the false-positive rate small even when false alarms overwhelm true alerts. Precision-Recall AUC directly evaluates the trade-off between catching real cancellations (recall) and keeping proactive calls actionable (precision) on the rare positive class.

## 2. Leakage Audit with Evidence

Training a plain logistic regression with `refund_issued` and `delivery_time_min` included produces an artificially inflated test **ROC-AUC = `0.9980`** (PR-AUC = `0.9635`). Both columns are post-outcome variables unavailable when an order is placed: `refund_issued` is recorded only after a cancellation or failed delivery occurs, and `delivery_time_min` is observed only after delivery finishes. Both are removed immediately and excluded from every subsequent model.

### Leakage Register (Order-Time Cancellation Risk)

| Column | Status | Reason / Availability Decision |
| --- | --- | --- |
| refund_issued | Excluded (Leaky) | Recorded only after order outcome (100% of cancelled orders get a refund); unavailable at order placement. |
| delivery_time_min | Excluded (Leaky) | Actual realised delivery duration observed only after completion; unavailable at order placement. |
| order_id | Excluded | Arbitrary sequential identifier with no generalisable risk signal. |
| customer_id | Excluded | High-cardinality user identifier; omitted to prevent overfitting to historical IDs. |
| is_value_outlier | Excluded | Audit flag derived from training IQR fences; raw order_value_inr already encodes basket size. |
| cancelled | Excluded (Target) | Binary classification target variable. |
| prep_time_min | Kept (Available) | Consistent with Stage 1: treated as live restaurant prep-time estimate available at checkout. |
| rider_load | Kept (Available) | Consistent with Stage 1: treated as live active-order load of the local rider pool at order placement. |

## 3. Logistic Regression (Default vs Class-Weighted, Leak-Free)

| Variant (Threshold 0.50, Test Set) | TN | FP | FN | TP | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Default Logistic Regression | 2,228 | 7 | 144 | 13 | 0.6500 | 0.0828 | 0.1469 |
| Balanced Logistic Regression (`class_weight='balanced'`) | 1,649 | 586 | 43 | 114 | 0.1629 | 0.7261 | 0.2660 |

- **Hand-computed metric assertions**: Precision, recall, and F1 computed directly from `(TN, FP, FN, TP)` matched scikit-learn's library metrics to within `1e-12` for both variants.

### Predicted Probabilities vs Hard Class Predictions (5 Test Orders, Default LogReg)

| order_id | Predicted Probability | Hard Prediction (0.50) | Actual cancelled |
| --- | --- | --- | --- |
| 100376 | 0.0194 | 0 | 0 |
| 105045 | 0.1979 | 0 | 0 |
| 105272 | 0.0114 | 0 | 0 |
| 104708 | 0.0071 | 0 | 0 |
| 108498 | 0.8181 | 1 | 1 |

Hard predictions at 0.50 discard ranking information—orders with 0.03 and 0.45 risk both map to `0`—whereas continuous probabilities allow cost-sensitive threshold selection.

## 4. Five-Approach Comparison (Identical Stratified 5-Fold CV, Seed 42)

All five approaches used the exact same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` splits. For approach (c), SMOTE runs strictly inside each training fold via `imblearn.pipeline.Pipeline`; validation folds and the test set are never oversampled. For approach (e), `scale_pos_weight = 8942/626 = 14.28`.

| Approach | CV Precision | CV Recall | CV F1 | CV PR-AUC Mean | CV PR-AUC Std | CV ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| (a) Logistic Regression (default) | 0.5137 | 0.0527 | 0.0951 | 0.2640 | 0.0403 | 0.7787 |
| (b) Logistic Regression (class_weight='balanced') | 0.1525 | 0.6838 | 0.2493 | 0.2520 | 0.0343 | 0.7760 |
| (c) Logistic Regression + SMOTE (imblearn Pipeline) | 0.1541 | 0.6854 | 0.2515 | 0.2544 | 0.0349 | 0.7743 |
| (d) Random Forest (class_weight='balanced') | 0.1949 | 0.5495 | 0.2874 | 0.2455 | 0.0326 | 0.7707 |
| (e) XGBoost (scale_pos_weight) | 0.1672 | 0.6741 | 0.2677 | 0.2764 | 0.0368 | 0.7839 |

- **Winner by mean CV PR-AUC**: **`(e) XGBoost (scale_pos_weight)`** (`PR-AUC = 0.2764 +/- 0.0368`).
- Note on near-tie: the top two models (`(e) XGBoost (scale_pos_weight)` at `0.2764` and `(a) Logistic Regression (default)` at `0.2640`) differ by `0.0124`, which is smaller than one fold standard deviation (`0.0368`). We report this near-tie transparently and still select `(e) XGBoost (scale_pos_weight)` by the pre-specified highest mean CV PR-AUC criterion.

## 5. Interpretable Decision Tree, Pruning, and Hand-Computed Root Gini

| Decision Tree Variant | Train PR-AUC | Test PR-AUC | Train–Test Gap |
| --- | --- | --- | --- |
| Unpruned (`max_depth=None`) | 1.0000 | 0.0771 | 0.9229 |
| Pruned (`max_depth=4, min_samples_leaf=30`) | 0.2136 | 0.2102 | 0.0034 |

Pruning reduces the train–test PR-AUC gap from `0.9229` to `0.0034` while raising test PR-AUC from `0.0771` to `0.2102` by eliminating deep leaf memorisation.

- **Root Gini impurity assertion**:
  - Hand formula `1 - (p0^2 + p1^2)` with `p0 = 0.934574`, `p1 = 0.065426` -> **`0.122291609574`**
  - scikit-learn `tree_.impurity[0]` -> **`0.122291609574`** (`abs diff < 1e-9` passed).

### Pruned Tree Rules (`max_depth = 4`)

```text
|--- num__distance_km <= 8.27
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 1073.50
|   |   |   |--- num__rider_load <= 2.50
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  2.50
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  1073.50
|   |   |   |--- num__rider_load <= 3.50
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  3.50
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 4.50
|   |   |   |--- num__order_value_inr <= 1150.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  1150.00
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  4.50
|   |   |   |--- num__order_value_inr <= 829.50
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  829.50
|   |   |   |   |--- class: 1
|--- num__distance_km >  8.27
|   |--- num__rider_load <= 2.50
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= 1013.50
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  1013.50
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= 586.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  586.00
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  2.50
|   |   |--- num__order_value_inr <= 290.50
|   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  290.50
|   |   |   |--- cat__cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0
```

## 6. Cost-Based Threshold Tuning (INR 120/Miss, INR 15/False Alarm)

Thresholds `0.05` to `0.95` (step `0.01`) were swept strictly on the training **out-of-fold** probabilities of `(e) XGBoost (scale_pos_weight)` (test set untouched).

### Selected Threshold Sweep Points (Training OOF)

| Threshold | OOF Expected Cost (INR / 1,000 orders) | OOF Recall | OOF Precision |
| --- | --- | --- | --- |
| 0.05 | 13988.82 | 1.0000 | 0.0656 |
| 0.10 | 13251.99 | 0.9936 | 0.0688 |
| 0.15 | 12065.22 | 0.9696 | 0.0745 |
| 0.20 | 10616.64 | 0.9457 | 0.0835 |
| 0.30 | 8276.02 | 0.8690 | 0.1053 |
| 0.40 | 6781.98 | 0.7827 | 0.1314 |
| 0.50 | 5855.46 | 0.6741 | 0.1671 |
| 0.60 (optimal) | 5556.02 | 0.5351 | 0.2160 |
| 0.70 | 5991.85 | 0.3546 | 0.2734 |
| 0.90 | 7702.24 | 0.0208 | 0.5909 |

- **Chosen threshold**: **`0.60`** (minimum OOF expected cost = `INR 5556.02` per 1,000 orders; saved in `models/cancel_threshold.json`).

### Test-Set Evaluation at Cost-Optimal Threshold vs Default 0.50 (`(e) XGBoost (scale_pos_weight)`, Test PR-AUC = `0.3534`, ROC-AUC = `0.8025`)

| Threshold | Test Cost (INR / 1,000 orders) | Test Recall | Test Precision | Confusion Matrix |
| --- | --- | --- | --- | --- |
| Cost-optimal (0.60) | 5461.96 | 0.5669 | 0.2139 | TN=1908, FP=327, FN=68, TP=89 |
| Default (0.50) | 5712.79 | 0.6943 | 0.1714 | TN=1708, FP=527, FN=48, TP=109 |

## 7. Model Explainability with SHAP (`TreeExplainer` on XGBoost)

### Global Top 5 Features by Mean Absolute SHAP Value

| Rank | Feature | Mean |SHAP| (log-odds) |
| --- | --- | --- |
| 1 | num__rider_load | 0.4238 |
| 2 | cat__payment_mode_cod | 0.3905 |
| 3 | num__distance_km | 0.3794 |
| 4 | num__order_value_inr | 0.3634 |
| 5 | num__promo_used | 0.1930 |

### Local Explanations and Additivity Check (Raw Log-Odds Margin)

| Case | order_id | Pred Prob | Base Value | Base + Sum(SHAP) | Raw Margin | Abs Diff | Top 3 Contributions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Highest predicted risk | 107570 | 0.9287 | +0.0475 | +2.5674 | +2.5674 | 1.19e-06 | num__distance_km (+0.6326); cat__weather_heavy_rain (+0.5842); cat__payment_mode_cod (+0.4984) |
| Median predicted risk | 110794 | 0.3202 | +0.0475 | -0.7528 | -0.7528 | 1.23e-07 | num__order_value_inr (+0.6699); num__rider_load (-0.3918); num__items (-0.3629) |
| Lowest predicted risk | 107391 | 0.0367 | +0.0475 | -3.2674 | -3.2674 | 9.57e-07 | num__rider_load (-0.5729); num__promo_used (-0.5325); num__distance_km (-0.4735) |

All three orders satisfy `|base_value + sum(SHAP) - output_margin| < 1e-4`.

### Plain-Language Operations Summary

- **Highest predicted risk (order `107570`, risk `92.9%`)**: High cancellation alert driven primarily by `num__distance_km` (COD payment, heavy_rain, 10.7 km distance, rider load 3 in Pune); operations should place a proactive confirmation call before dispatch.
- **Median predicted risk (order `110794`, risk `32.0%`)**: Typical risk profile in Bengaluru (UPI, clear, 3.0 km distance, rider load 1) where `num__order_value_inr` pushes risk modestly from baseline without triggering urgent intervention.
- **Lowest predicted risk (order `107391`, risk `3.7%`)**: Very safe order in Mumbai (UPI, clear, 2.1 km distance, rider load 1) where `num__rider_load` strongly reduces log-odds below baseline, requiring no intervention.

## 8. Saved Pipeline Artefacts

- **Pipeline**: `models/cancel_pipeline.joblib` (first step: `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`)
  - File size: `0.0320 MB` (`33,573` bytes — under 25 MB)
  - SHA-256: `e4e549b53ca9208b8c5719740bf98fb9e330c841579d14766de4ff3282bd85e0`
  - Reload check: 5-row test probabilities matched within `1e-9`.
- **Threshold file**: `models/cancel_threshold.json` (`threshold = 0.60`).
