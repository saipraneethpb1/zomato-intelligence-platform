# Model Card — Cancellation-Risk Classifier

## Model Overview
- **Model name & version**: `cancel-xgb-v1.0` (`XGBClassifier` with `scale_pos_weight=14.28`, `max_depth=3`, `n_estimators=120`, `learning_rate=0.05`) wrapped in a scikit-learn Pipeline starting with `FunctionTransformer(build_features)`.
- **Artifacts**: `models/cancel_pipeline.joblib` (0.0320 MB) and `models/cancel_threshold.json` (`threshold = 0.60`).
- **Owner**: Order Intelligence Engineering Team.

## Intended Use
- **Primary use**: Score incoming orders at placement time for pre-delivery cancellation risk so operations can route high-risk orders to proactive confirmation calls and medium-risk orders to automated confirmation nudges.
- **Out-of-scope uses**: Must **not** be used to automatically reject or cancel customer orders, ban customers, or remove Cash-on-Delivery access without human review.

## Training Data
- **Source**: Cleaned Part A split `data/train.csv` (`n = 9,568`; 626 cancelled = 6.54%, 8,942 completed = 93.46%) joined with `data/restaurants.csv`.
- **Leakage controls**: Explicitly excludes post-outcome columns `refund_issued` and `delivery_time_min` (demonstrated to inflate ROC-AUC to 0.9980 when leaked), plus `order_id`, `customer_id`, and `is_value_outlier`.

## Evaluation Metrics (Held-Out `data/test.csv`, `n = 2,392`, Threshold = `0.60`)
- **Overall**: PR-AUC = **`0.3534`** (5.4x no-skill rate `0.0656`), Recall = **`0.5669`**, Precision = **`0.2139`**, Expected Cost = **`INR 5461.96` / 1,000 orders** (vs `INR 5,712.79` at default 0.50).

### Segment Performance & Fairness by City
| City | Test Orders | Positives | Selection Rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.1776 | 0.4848 | 0.1567 | 0.1739 |
| Delhi | 450 | 25 | 0.1533 | 0.6000 | 0.1271 | 0.2174 |
| Hyderabad | 426 | 29 | 0.1667 | 0.5862 | 0.1360 | 0.2394 |
| Mumbai | 525 | 29 | 0.1962 | 0.6552 | 0.1694 | 0.1845 |
| Pune | 473 | 41 | 0.1712 | 0.5366 | 0.1366 | 0.2716 |

- Demographic Parity Difference = `0.0429`, Equal-Opportunity Difference = `0.1703`, Selection Ratio = `0.7816` (FLAGGED (< 0.80)).

## Limitations
- Rare positive class (~6.5%) produces moderate precision (~21.4% at threshold 0.60), meaning roughly 4 out of 5 flagged calls are false alarms—acceptable only because a missed cancellation costs 8x a confirmation call (INR 120 vs INR 15).
- Per-city test positive counts are small (25–41 per city), creating high sampling variance in subgroup TPR.
- Trained on 4 months of synthetic winter/spring data; monsoon weather spikes or new payment rails require monitoring via `mlops/drift.py` and periodic retraining.

## Ethical Considerations
- Because `payment_mode=cod` is a strong risk signal, overly aggressive flagging could disproportionately hassle Cash-on-Delivery customers who lack digital banking access; human confirmation calls must remain polite and supportive, never punitive.
- Every prediction is explainable via TreeSHAP (`reports/partB_cancel_risk.md`), and human agents retain override authority in the high-risk band.
