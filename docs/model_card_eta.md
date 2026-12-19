# Model Card — Delivery-Time (ETA) Regression Model

## Model Overview
- **Model name & version**: `eta-lasso-v1.0` (`Lasso(alpha=0.012915)` inside a scikit-learn Pipeline starting with `FunctionTransformer(build_features)`).
- **Artifact**: `models/eta_pipeline.joblib` (0.0033 MB).
- **Owner**: Order Intelligence Engineering Team.

## Intended Use
- **Primary use**: Predict expected food-delivery duration in minutes (`delivery_time_min`) at checkout so customers receive accurate arrival promises.
- **Out-of-scope uses**: Not intended for rider payroll penalties, emergency dispatch, or cities outside Bengaluru, Mumbai, Delhi, Hyderabad, and Pune without retraining.

## Training Data
- **Source**: Cleaned Part A split `data/train.csv` (`n = 9,568` orders from `2026-01-01` to `2026-04-30`, stratified 80/20 on `cancelled`) joined with `data/restaurants.csv`.
- **Leakage controls**: Excludes `order_id`, `customer_id`, `cancelled`, `refund_issued`, and `is_value_outlier`; keeps live checkout estimates `prep_time_min` and `rider_load`. All medians, scalers, one-hot categories, and `restaurant_id` frequency counts are learned from training data only.

## Evaluation Metrics (Held-Out `data/test.csv`, `n = 2,392`)
- **Overall**: Test RMSE = **`4.9123` min** (-66.70% vs mean baseline 14.7496 min), MAE = **`3.5394` min**, R^2 = **`0.8891`**.

### Performance by City
| City | Test Orders | RMSE (min) |
| --- | --- | --- |
| Bengaluru | 518 | 4.6807 |
| Delhi | 450 | 4.6699 |
| Hyderabad | 426 | 4.9204 |
| Mumbai | 525 | 4.8140 |
| Pune | 473 | 5.4557 |

### Performance by Distance Band
| Distance Band | Test Orders | RMSE (min) |
| --- | --- | --- |
| Short (<= 3.0 km) | 950 | 3.5930 |
| Medium (3.0–6.0 km) | 866 | 4.1547 |
| Long (> 6.0 km) | 485 | 5.2335 |
| Distance missing | 91 | 13.7579 |

## Limitations
- Error spread increases with trip distance (from 3.59 min on short trips to 5.24 min on long trips); UI should display wider ETA intervals on long orders.
- Orders with missing `distance_km` suffer substantially higher RMSE (`13.76` min) due to median fallback; checkout API enforces valid positive distance.
- Assumes live `prep_time_min` and `rider_load` telemetry remain calibrated; stale feeds will introduce systematic bias.

## Ethical Considerations
- Overly optimistic ETAs harm customer trust and pressure delivery riders to speed unsafely; presenting calibrated ETA ranges (especially in rain and long distances) protects rider road safety.
- Model files use joblib/pickle and must only be loaded from trusted, hash-verified artifact stores.
