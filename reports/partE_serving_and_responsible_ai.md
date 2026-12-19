# Part E — Serving, MLOps, Monitoring, Drift and Responsible AI

## 1. FastAPI Service and Training-Serving Parity (`app/main.py`, `tests/api_checks.py`)

The FastAPI service loads `models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`, `models/cancel_threshold.json`, and `SupportAssistant` once inside its ASGI `lifespan` startup hook and exposes six endpoints (`GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`). Both saved pipelines begin with `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`, ensuring live requests pass through the exact same feature engineering and training-set restaurant frequency map used offline (`max diff < 1e-9` verified across 5 complete rows of `data/test.csv` inside `with TestClient(app) as client:`).

## 2. Packaging and Release Gates (`Dockerfile`, `mlops/pipeline_gates.py`)

- **Container image (`Dockerfile`)**: Based on `python:3.12-slim`, copies and installs `requirements.txt` with `--extra-index-url https://download.pytorch.org/whl/cpu` before copying application code so dependency layers are cached, and starts Uvicorn on `0.0.0.0:8000`.
- **Three release gates (`mlops/pipeline_gates.py`)**:
  - **Data-Quality Gate**: Checks zero NaNs after pipeline imputation, exact transformed feature count, binary `cancelled` target, no constant input features, and minority-class share `>= 0.05`.
  - **Model Gate**: Checks ETA test RMSE `>= 30%` below baseline, cancel-risk PR-AUC `>= 2x` positive rate, and zero NaN probabilities.
  - **Output Gate**: Checks all ETA predictions `> 0` and all cancel-risk labels in `{0, 1}`.
- **Why the 5% minority-class threshold is configurable**: Because genuinely rare events such as fraud or extreme delivery failures can naturally occur below 5% prevalence, making the threshold configurable (`--min-minority-share`) prevents valid rare-event datasets from being blocked while still catching accidental label corruption or single-class data drops.

## 3. Structured JSONL Logging and Latency Benchmark (200 Simulated Requests)

Every prediction request appends one JSON line to `logs/predictions.jsonl` (gitignored) containing only `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms`—never raw request payloads, user text, or personal identifiers. `mlops/monitoring.py` tracks counters (`total_predictions`, `total_errors`), a rolling 100-request gauge (`recent_cancel_flag_rate_last_100`), and latency percentiles.

### Latency Distribution and Monitoring Snapshot (`n = 200` Requests)

| Metric | Value |
| --- | --- |
| Total predictions (counter) | 200 |
| Total errors (counter) | 0 |
| Cancel-risk flag rate, last 100 (gauge) | 0.1667 |
| Mean latency (ms) | 9.425 |
| **P50 latency (ms)** | **5.361** |
| **P95 latency (ms)** | **43.582** |
| **P99 latency (ms)** | **45.930** |

**Why P99 matters more than the average**: A low mean latency hides tail spikes that happen during checkout surges or support-retrieval calls, whereas P99 measures the worst-case experience felt by the slowest 1% of customers (thousands of orders per day at Zomato scale) who abandon carts when checkout stalls.

### 20 Sample Structured Log Lines (`logs/predictions.jsonl`)

```json
{"timestamp": "2026-12-20T08:05:56.042962+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 49.421949, "confidence": 1.0, "latency_ms": 55.2422}
{"timestamp": "2026-12-20T08:05:56.067589+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.177802, "latency_ms": 19.0485}
{"timestamp": "2026-12-20T08:05:56.087227+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 56.967229, "confidence": 1.0, "latency_ms": 14.1309}
{"timestamp": "2026-12-20T08:05:56.106977+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.674481, "latency_ms": 14.4863}
{"timestamp": "2026-12-20T08:05:56.126383+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 58.781395, "confidence": 1.0, "latency_ms": 14.1648}
{"timestamp": "2026-12-20T08:05:56.145702+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.173976, "latency_ms": 14.5139}
{"timestamp": "2026-12-20T08:05:56.164501+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 35.395724, "confidence": 1.0, "latency_ms": 13.7199}
{"timestamp": "2026-12-20T08:05:56.183580+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.080097, "latency_ms": 14.1701}
{"timestamp": "2026-12-20T08:05:56.202947+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 58.53438, "confidence": 1.0, "latency_ms": 14.005}
{"timestamp": "2026-12-20T08:05:56.222707+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.883362, "latency_ms": 14.7441}
{"timestamp": "2026-12-20T08:05:57.559884+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "ZPOL-RF-02", "confidence": 0.672474, "latency_ms": 45.9281}
{"timestamp": "2026-12-20T08:05:57.607094+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "ZPOL-DL-01", "confidence": 0.453065, "latency_ms": 45.4833}
{"timestamp": "2026-12-20T08:05:57.652242+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "ZPOL-PY-02", "confidence": 0.474071, "latency_ms": 43.3608}
{"timestamp": "2026-12-20T08:05:57.696755+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "ZPOL-GC-04", "confidence": 0.43711, "latency_ms": 42.7415}
{"timestamp": "2026-12-20T08:05:57.704292+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "refused", "confidence": 0.126502, "latency_ms": 5.9248}
{"timestamp": "2026-12-20T08:05:57.749132+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "ZPOL-RF-02", "confidence": 0.672474, "latency_ms": 43.4489}
{"timestamp": "2026-12-20T08:05:57.796641+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "ZPOL-DL-01", "confidence": 0.453065, "latency_ms": 45.778}
{"timestamp": "2026-12-20T08:05:57.843511+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "ZPOL-PY-02", "confidence": 0.474071, "latency_ms": 45.1916}
{"timestamp": "2026-12-20T08:05:57.888509+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "ZPOL-GC-04", "confidence": 0.43711, "latency_ms": 43.3609}
{"timestamp": "2026-12-20T08:05:57.895722+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "refused", "confidence": 0.126502, "latency_ms": 5.5431}
```

## 4. Data Drift Detection (`mlops/drift.py`)

Reference distribution: `data/train.csv` (`n = 9,568`). All six numeric inputs (`items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used`; missing values ignored) are monitored with two-sample KS and 10-quantile PSI (duplicate quantile edges dropped; empty bins smoothed with `1e-4`), and `weather` is monitored across its 4 categories (`clear`, `rain`, `heavy_rain`, `missing`).

### Table 4a — Reference (`train.csv`) vs Unshifted Test (`test.csv`, `n = 2,392`)

| Feature | Model Feature | Bins Used | KS Statistic | KS p-value | PSI | Drift Status |
| --- | --- | --- | --- | --- | --- | --- |
| items | Yes | 6 | 0.0080 | 9.996e-01 | 0.0007 | no drift |
| order_value_inr | Yes | 10 | 0.0133 | 8.861e-01 | 0.0017 | no drift |
| distance_km | Yes | 10 | 0.0142 | 8.471e-01 | 0.0031 | no drift |
| prep_time_min | Yes | 10 | 0.0144 | 8.324e-01 | 0.0030 | no drift |
| rider_load | Yes | 5 | 0.0048 | 1.000e+00 | 0.0009 | no drift |
| promo_used | Yes | 1 | 0.0080 | 9.996e-01 | 0.0000 | no drift |
| weather (4 categories) | Yes | 4 | N/A | N/A | 0.0007 | no drift |

### Table 4b — Reference (`train.csv`) vs Shifted Test (`+4 km distance_km`, `heavy_rain` raised to 25% = 598/2,392 rows, seed 42)

| Feature | Model Feature | Bins Used | KS Statistic | KS p-value | PSI | Drift Status |
| --- | --- | --- | --- | --- | --- | --- |
| items | Yes | 6 | 0.0080 | 9.996e-01 | 0.0007 | no drift |
| order_value_inr | Yes | 10 | 0.0133 | 8.861e-01 | 0.0017 | no drift |
| distance_km | Yes | 10 | 0.6178 | 3.409e-321 | 4.8945 | significant drift |
| prep_time_min | Yes | 10 | 0.0144 | 8.324e-01 | 0.0030 | no drift |
| rider_load | Yes | 5 | 0.0048 | 1.000e+00 | 0.0009 | no drift |
| promo_used | Yes | 1 | 0.0080 | 9.996e-01 | 0.0000 | no drift |
| weather (4 categories) | Yes | 4 | N/A | N/A | 0.2326 | significant drift |

- **Retraining rule**: If any core model feature exceeds `PSI > 0.20` (significant drift) for two consecutive daily windows—or if two or more features stay in the `0.10–0.20` monitor band alongside a >5% rise in rolling ETA RMSE or cancel cost—the team triggers a shadow retrain on the most recent 60 days of verified labels. The retrained candidate is promoted to production only after passing all three `mlops/pipeline_gates.py` checks and matching or beating the incumbent on a fresh out-of-time holdout.

## 5. Responsible AI

### 5a. Fairness Audit by City (Cancel-Risk Model at Threshold `0.60`, Test Set `n = 2,392`)

| City | Test Orders | Positives (Cancelled) | Selection Rate | TPR (Recall) | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.1776 | 0.4848 | 0.1567 | 0.1739 |
| Delhi | 450 | 25 | 0.1533 | 0.6000 | 0.1271 | 0.2174 |
| Hyderabad | 426 | 29 | 0.1667 | 0.5862 | 0.1360 | 0.2394 |
| Mumbai | 525 | 29 | 0.1962 | 0.6552 | 0.1694 | 0.1845 |
| Pune | 473 | 41 | 0.1712 | 0.5366 | 0.1366 | 0.2716 |

- **Demographic Parity Difference** (`max(sel) - min(sel)`): **`0.0429`**
- **Equal-Opportunity Difference** (`max(TPR) - min(TPR)`): **`0.1703`**
- **Selection Ratio** (`min(sel) / max(sel)`): **`0.7816`** — **FLAGGED (< 0.80)**

**Honest interpretation**: Each city contains only `25` to `41` cancelled orders in the held-out test set, so a shift of just 2–3 orders moves a city's TPR by ~7–10 percentage points; thus moderate per-city gaps here largely reflect small-sample variance rather than systematic geographic bias (indeed, city was not a causal driver in the data-generating process).

**Proposed mitigation and trade-off**: If persistent geographic disparities appear on larger production volumes, apply city-calibrated post-processing thresholds (or remove `city` entirely from the feature set) so every city satisfies `selection_ratio >= 0.80` and narrower equal-opportunity gaps; the trade-off is a slight increase in overall expected dispatch/call cost per 1,000 orders because city-specific thresholds depart from the unconstrained global cost optimum.

### 5b. Privacy Classification Table (All 8 Generated Data Files)

| File | Column / Key | Classification | Justification |
| --- | --- | --- | --- |
| orders.csv | order_id | Direct identifier | Uniquely identifies an individual customer transaction. |
| orders.csv | customer_id | Direct identifier | Directly links orders to an individual customer account. |
| orders.csv | restaurant_id | Non-identifying | Identifies a commercial merchant, not a natural person. |
| orders.csv | order_ts | Quasi-identifier | Timestamp combined with city and basket value can re-identify an individual. |
| orders.csv | city | Quasi-identifier | Geographic attribute that narrows individual identity when combined. |
| orders.csv | items | Quasi-identifier | Basket size helps distinguish atypical/large orders. |
| orders.csv | order_value_inr | Quasi-identifier | Exact monetary amount can link to bank/UPI statements. |
| orders.csv | distance_km | Quasi-identifier | Approximates home/drop-off radius around a known restaurant. |
| orders.csv | prep_time_min | Non-identifying | Kitchen operational duration. |
| orders.csv | rider_load | Non-identifying | Aggregate fleet workload metric. |
| orders.csv | weather | Non-identifying | Ambient city weather condition. |
| orders.csv | payment_mode | Quasi-identifier | Payment preference narrows user profile when joined with amount/time. |
| orders.csv | promo_used | Non-identifying | Binary promotional flag. |
| orders.csv | delivery_time_min | Non-identifying | Total elapsed delivery duration. |
| orders.csv | cancelled | Non-identifying | Order lifecycle outcome flag. |
| orders.csv | refund_issued | Non-identifying | Post-order financial settlement flag. |
| restaurants.csv | restaurant_id | Non-identifying | Merchant catalogue identifier (business entity). |
| restaurants.csv | cuisine | Non-identifying | Public restaurant menu category. |
| restaurants.csv | rating | Non-identifying | Aggregate merchant rating. |
| restaurants.csv | avg_prep_min | Non-identifying | Merchant average kitchen preparation time. |
| restaurants.csv | price_tier | Non-identifying | Coarse merchant price band (1–3). |
| customers.csv | customer_id | Direct identifier | Directly identifies a customer record across tables. |
| customers.csv | city | Quasi-identifier | Geographic location attribute. |
| customers.csv | monthly_orders | Quasi-identifier | Behavioural frequency signature. |
| customers.csv | avg_order_value_inr | Quasi-identifier | Behavioural spend signature. |
| customers.csv | promo_share | Quasi-identifier | Behavioural coupon-sensitivity ratio. |
| customers.csv | late_night_share | Quasi-identifier | Behavioural time-of-day habit. |
| anomaly_truth.csv | order_id | Direct identifier | Links directly to specific anomalous customer orders. |
| interactions.csv | user_id | Direct identifier | Identifies an individual panel user across ratings. |
| interactions.csv | restaurant_id | Non-identifying | Merchant identifier. |
| interactions.csv | rating | Quasi-identifier | Sparse combination of rated restaurants and scores can fingerprint a user. |
| tickets.csv | ticket_id | Direct identifier | Unique customer-support case identifier. |
| tickets.csv | text | Quasi-identifier | Free-text customer messages frequently contain incidental personal details. |
| tickets.csv | category | Non-identifying | Coarse support routing label. |
| help_center.json | doc_id | Non-identifying | Public policy document code. |
| help_center.json | text | Non-identifying | Public help-centre policy text. |
| golden_set.json | question | Non-identifying | Synthetic benchmark evaluation query. |
| golden_set.json | expected_doc_id | Non-identifying | Expected policy document code for retrieval testing. |

- **Pseudonymisation vs Anonymisation**: *Pseudonymisation* replaces direct identifiers with reversible or linkable tokens (such as salted hashes or customer IDs) that can still be re-identified with a lookup key or auxiliary data, whereas *anonymisation* irreversibly removes or aggregates identifying information so that a natural person can no longer be singled out by any reasonable means.
- **Prediction-log identifier decision**: Prediction logs (`logs/predictions.jsonl`) store **no customer, order, or ticket identifiers at all**—not even pseudonymised—because latency, confidence, flag-rate monitoring, and drift aggregation do not require user identity, eliminating re-identification risk and GDPR/DPDP deletion overhead on log archives.

### 5c. Three-Band Human Oversight Policy (Derived from Stage 2 Cost Sweep)

| Cancel-Risk Band | Operational Action | Expected Orders / 1,000 | Observed Cancel Rate | Cost Implication |
| --- | --- | --- | --- | --- |
| Low Risk (p < 0.35) | No intervention (standard automated dispatch) | 545.2 | 1.92% | INR 0 intervention cost; ~10.5 missed cancellations/1,000 orders (~INR 1254). |
| Medium Risk (0.35 <= p < 0.60) | Automated proactive confirmation message (in-app / push prompt) | 280.9 | 6.40% | Low-touch automated nudge (~INR 0–2/order); captures moderate-risk pool (~18.0 actual cancellations/1,000) without burning human call capacity. |
| High Risk (p >= 0.60) | Human support confirmation call before rider dispatch (with override authority) | 173.9 | 21.39% | INR 15/call (~INR 2609 gross call spend/1,000; FP call cost INR 2051), saving INR 120 per prevented dispatch miss. |

### 5d. Model Cards and Architectural Decision Records

- ETA Model Card: `docs/model_card_eta.md`
- Cancel-Risk Model Card: `docs/model_card_cancel_risk.md`
- Decision Records & Risk Register: `docs/decisions.md`
