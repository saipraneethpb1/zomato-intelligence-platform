# Part B, Stage 1 — Delivery-Time (ETA) Regression Model

## 1. Problem Framing and Baseline

- **Business objective**: Show customers an accurate, trustworthy delivery-time estimate at checkout.
- **ML framing**: Supervised tabular regression predicting continuous `delivery_time_min` (minutes).
- **Primary metric**: Root Mean Squared Error (RMSE, in minutes), which penalises large ETA misses that hurt customer trust.
- **Baseline**: Predict the training-set mean (`53.917` min) for every order.
  - Baseline test RMSE (reporting figure only, not used for model selection): **`14.7496` min**.
  - **Success criterion** (at least 30% RMSE reduction vs baseline): test RMSE `<= 10.3247` min.
- **Final model outcome (`FINAL` row of `experiments/experiment_log.csv`)**: `Lasso` achieves test RMSE = **`4.9123` min** (MAE = `3.5394` min, R^2 = `0.8891`), a **`66.70%`** reduction below baseline — **MEETS** the 30% target.

## 2. Feature Engineering, Rank Verification, and Leakage Register

`build_features(df, freq_counts)` in `src/features.py` is embedded as the first step of every saved pipeline via `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`. Because `restaurant_id` frequency counts use no target information, computing `freq_counts` once on `data/train.csv` and serialising it inside the pipeline prevents training-serving skew and never touches test or live request distributions. All imputation medians/modes, scalers, and one-hot categories are fitted strictly inside cross-validation folds on training data.

- **Engineered features**: Restaurant metadata join (`cuisine`, `rating`, `avg_prep_min`, `price_tier`), `order_hour`, `is_peak_hour` (19–21 inclusive), cyclical `hour_sin` and `hour_cos`, `restaurant_order_freq`, interaction `dist_x_rain` (`distance_km * rain_or_heavy_rain`), and binned `distance_band` (`short <= 3 km`, `medium 3–6 km`, `long > 6 km`).
- **Linear-family rank check (`OneHotEncoder(drop="first", handle_unknown="ignore")`)**:
  - Design matrix shape with intercept column: `9568 x 33`
  - Computed rank (`np.linalg.matrix_rank`): **`33`** (equals `X.shape[1] + 1 = 33` — full column rank verified).
  - Dropped baseline categories: `city=Bengaluru`, `weather=clear`, `payment_mode=card`, `cuisine=Biryani`, `distance_band=long`.

### Leakage Register (`orders.csv` Columns)

| Column | Status | Reason / Availability Decision |
| --- | --- | --- |
| order_id | Excluded | Arbitrary sequential identifier; carries no causal signal and risks memorisation. |
| customer_id | Excluded | High-cardinality user ID; not generalisable to unseen customers. |
| delivery_time_min | Excluded (Target) | Regression target variable itself. |
| cancelled | Excluded | Post-order outcome unknown at ETA prediction time; target of Stage 2. |
| refund_issued | Excluded | Recorded only after delivery or cancellation outcome; severe target leakage. |
| is_value_outlier | Excluded | Audit flag derived from dataset-level IQR fences; raw order_value_inr already carries basket size. |
| prep_time_min | Kept (Available) | Treated as the restaurant's live kitchen prep-time estimate reported at checkout/order placement; therefore included in both training and Part E serving. |
| rider_load | Kept (Available) | Treated as the live active-order load of the nearby/assigned rider pool at dispatch estimation time; therefore included in both training and Part E serving. |

## 3. Linear Regression and k-Nearest Neighbours

### Linear Regression — Top 3 Largest Coefficients (by Absolute Value)

| Feature | Coefficient (min) | Interpretation |
| --- | --- | --- |
| cat__weather_heavy_rain | +13.9230 | Difference relative to baseline `weather=clear`: `weather=heavy_rain` changes ETA by +13.92 min. |
| num__distance_km | +11.0504 | +1 SD (2.71 units) changes ETA by +11.05 min (about +4.08 min per +1 unit of `distance_km`). |
| cat__weather_rain | +5.8625 | Difference relative to baseline `weather=clear`: `weather=rain` changes ETA by +5.86 min. |

### k-Nearest Neighbours 5-Fold CV Sweep (Odd k from 3 to 31)

| k | CV RMSE Mean (min) | CV RMSE Std (min) |
| --- | --- | --- |
| 3 | 7.5840 | 0.2146 |
| 5 | 7.1724 | 0.2364 |
| 7 | 7.0220 | 0.2549 |
| 9 | 6.9313 | 0.2585 |
| 11 | 6.9029 | 0.2678 |
| 13 | 6.8913 | 0.2745 |
| 15 | 6.8876 | 0.2805 |
| 17 | 6.8849 | 0.2775 |
| 19 | 6.9011 | 0.2663 |
| 21 | 6.9142 | 0.2673 |
| 23 | 6.9273 | 0.2661 |
| 25 | 6.9512 | 0.2701 |
| 27 | 6.9682 | 0.2681 |
| 29 | 6.9858 | 0.2694 |
| 31 | 7.0014 | 0.2656 |

- **Best k**: `k = 17` with 5-fold CV RMSE = `6.8849` min (still far behind linear and boosted models because Euclidean distance degrades across many one-hot dimensions and misses additive linear scaling).

## 4. Regularised Linear Models (10-Point Log Grid: `1e-3` to `1e2`)

| Model | Chosen Hyperparameters | CV RMSE Mean | CV RMSE Std | Val RMSE (80/20 split) |
| --- | --- | --- | --- | --- |
| Ridge | alpha=2.15443 | 4.7798 | 0.1405 | 4.7750 |
| Lasso | alpha=0.01292 | 4.7785 | 0.1422 | 4.7686 |
| ElasticNet | alpha=0.00359, l1_ratio=0.8 | 4.7793 | 0.1414 | 4.7724 |

- **Lasso feature sparsity**: At `alpha = 0.01292`, Lasso sets **`10`** coefficient(s) to exactly zero: `num__items`, `num__price_tier`, `num__hour_sin`, `num__hour_cos`, `cat__city_Mumbai`, `cat__city_Pune`, `cat__payment_mode_cod`, `cat__payment_mode_wallet`, `cat__cuisine_Pizza`, `cat__cuisine_South Indian`.
- **Why Lasso zeros coefficients while Ridge does not**: Lasso's L1 penalty creates sharp corners along the coordinate axes where the residual-sum-of-squares contours often intersect directly at zero, whereas Ridge's smooth L2 sphere has no corners on the axes and shrinks weak coefficients toward zero without setting them exactly to zero.

## 5. Tree Ensembles on the Single ETA Validation Split (80/20, Seed 42)

- **Random Forest (`n_estimators=200, max_depth=16, min_samples_leaf=5, oob_score=True`)**:
  - Out-of-Bag (OOB) R^2 on the 80% sub-train split: **`0.8681`**
  - Validation R^2 on the 20% ETA validation split: **`0.8649`** (Val RMSE = `5.2584` min)
  - Test R^2 (reporting figure only, excluded from `experiment_log.csv`): `0.8654`
- **XGBoost with Early Stopping (`early_stopping_rounds=25`, evaluated on the 20% ETA validation split only)**:
  - Best iteration: **`141`** (corresponding to `142` trees)
  - Validation RMSE: **`4.9437` min** (5-fold CV RMSE at `142` trees without early stopping: `4.9567` min).

### Random Forest — Top 5 Feature Importances (Impurity vs Permutation on Validation Split)

| Rank | Impurity-Based Feature | Impurity Share | Permutation Feature | Perm RMSE Drop (mean +/- std) |
| --- | --- | --- | --- | --- |
| 1 | num__distance_km | 0.6544 | num__distance_km | 10.2064 +/- 0.1389 |
| 2 | num__prep_time_min | 0.1492 | num__prep_time_min | 3.2692 +/- 0.1105 |
| 3 | num__dist_x_rain | 0.0584 | num__dist_x_rain | 1.6047 +/- 0.0607 |
| 4 | num__rider_load | 0.0271 | num__rider_load | 0.7424 +/- 0.0453 |
| 5 | num__is_peak_hour | 0.0228 | num__is_peak_hour | 0.7176 +/- 0.0468 |

Impurity-based importance can disagree with permutation importance because impurity splits favour high-cardinality or continuous features with many split points even when they add little out-of-sample predictive lift, whereas permutation importance measures the actual validation RMSE degradation when a feature is shuffled.

## 6. Tuning, Experiment Tracking, and Final Selection

- **Grid search**: Exhaustive `GridSearchCV` over Ridge (10 alphas), Lasso (10 alphas), and ElasticNet (30 alpha/l1_ratio pairs).
- **Randomised search**: `RandomizedSearchCV` over 20 sampled XGBoost configurations (no `early_stopping_rounds` inside CV).
- **Experiment log**: `13` runs logged in `experiments/experiment_log.csv` with `data_version = 00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d` (SHA-256 of `data/train.csv`) and test metrics populated exclusively in the single `FINAL` row.
- **Chosen model**: `Lasso` (`params = {"alpha": 0.012915}`), chosen strictly by lowest 5-fold CV RMSE (`4.7785` +/- `0.1422` min; Val RMSE = `4.7686` min).

## 7. Residual and Segment Analysis (Test Set, `n = 2,392`)

- **Overall residual (`actual - predicted`)**: mean = `-0.0421` min, standard deviation = `4.9132` min.
- **Business translation**: A typical delivery-time estimate is off by about **`3.54` minutes** on average (MAE), with root-mean-squared error of **`4.91` minutes** (R^2 = `0.8891`).

### Test RMSE and Residual Spread by City

| City | Test Orders | RMSE (min) | Residual Std (min) |
| --- | --- | --- | --- |
| Bengaluru | 518 | 4.6807 | 4.6850 |
| Delhi | 450 | 4.6699 | 4.6737 |
| Hyderabad | 426 | 4.9204 | 4.9261 |
| Mumbai | 525 | 4.8140 | 4.8184 |
| Pune | 473 | 5.4557 | 5.4472 |

### Test RMSE and Residual Spread by Distance Band (Cuts: `<= 3.0 km`, `3.0–6.0 km`, `> 6.0 km`)

| Distance Band | Test Orders | RMSE (min) | Residual Std (min) |
| --- | --- | --- | --- |
| Short (<= 3.0 km) | 950 | 3.5930 | 3.5948 |
| Medium (3.0 to 6.0 km) | 866 | 4.1547 | 4.1568 |
| Long (> 6.0 km) | 485 | 5.2335 | 5.2387 |
| Distance missing | 91 | 13.7579 | 13.8250 |

- **Error spread across distance**: Residual standard deviation widens steadily with trip length—from `3.59` min on short orders to `4.16` min on medium orders and `5.24` min on long orders—so the app should present a wider ETA range (confidence interval) on longer trips rather than a single narrow point promise.
- **Limitations**: The model's least reliable segment is orders with missing distance (`RMSE = 13.76` min) where median imputation cannot recover the true travel length, followed by long-distance orders (`> 6.0 km`) where traffic and routing variance grow with trip length. In addition, the model relies on live `prep_time_min` and `rider_load` telemetry at checkout, so stale kitchen or fleet estimates will degrade real-time accuracy.

## 8. Saved Pipeline Artefact

- **Path**: `models/eta_pipeline.joblib`
- **File size**: `0.0033 MB` (`3,458` bytes — well under the 25 MB limit)
- **SHA-256**: `42c459c84dcaa97e93b630b1d0f052d76387c5fb84220a6c1ef1938bb72af10b`
- **Reload verification**: Reloaded from disk and confirmed identical predictions on the first 5 rows of `data/test.csv` (`max diff < 1e-9`).
- **Security notice**: Joblib uses Python pickle serialisation; a saved `.joblib` model file must **never** be loaded from an untrusted source because deserialising untrusted pickle data can execute arbitrary code.
