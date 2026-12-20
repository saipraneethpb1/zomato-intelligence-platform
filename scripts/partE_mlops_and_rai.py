"""Part E: 200-request monitoring benchmark, drift report, fairness audit, privacy, oversight, and docs.

Run from repository root:
    PYTHONPATH=. python scripts/partE_mlops_and_rai.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)

from app.main import app, state
from mlops.drift import evaluate_drift, make_shifted_test
from mlops.pipeline_gates import evaluate_all_gates
from src.features import DISTANCE_BAND_CUTS, SERVING_RAW_INPUT_COLUMNS

FN_COST_INR = 120.0
FP_COST_INR = 15.0


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        safe = [str(c).replace("|", "\\|").replace("\n", " ") for c in r]
        lines.append("| " + " | ".join(safe) + " |")
    return "\n".join(lines)


def _run_200_request_benchmark(test_df: pd.DataFrame) -> dict[str, Any]:
    """Send 200 simulated requests through TestClient(app), recording fresh JSONL logs and latencies."""
    log_path = Path("logs/predictions.jsonl")
    if log_path.exists():
        log_path.unlink()

    complete = test_df.dropna(subset=SERVING_RAW_INPUT_COLUMNS).reset_index(drop=True)
    # 90 ETA + 90 Cancel-Risk + 20 Support/Ask = 200 simulated requests
    sample_questions = [
        "How long until my cancelled order's money comes back?",
        "My food came 40 minutes later than promised, do I get anything?",
        "Can I pay cash for a 4,500 rupee party order?",
        "What does ZPOL-GC-04 say?",
        "What is the capital city of France?",
    ]

    with TestClient(app) as client:
        for i in range(90):
            row = complete.iloc[i % len(complete)]
            payload = {
                "restaurant_id": int(row["restaurant_id"]),
                "order_ts": str(row["order_ts"]),
                "city": str(row["city"]),
                "items": int(row["items"]),
                "order_value_inr": float(row["order_value_inr"]),
                "distance_km": float(row["distance_km"]),
                "prep_time_min": float(row["prep_time_min"]),
                "rider_load": int(row["rider_load"]),
                "weather": str(row["weather"]),
                "payment_mode": str(row["payment_mode"]),
                "promo_used": int(row["promo_used"]),
            }
            r1 = client.post("/predict/eta", json=payload)
            assert r1.status_code == 200
            r2 = client.post("/predict/cancel-risk", json=payload)
            assert r2.status_code == 200

        for j in range(20):
            q = sample_questions[j % len(sample_questions)]
            r3 = client.post("/support/ask", json={"question": q})
            assert r3.status_code == 200

        snap = state.tracker.snapshot()

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 200, f"Expected 200 JSONL lines, got {len(lines)}"
    # Verify zero PII / zero raw request bodies in logs
    for ln in lines:
        obj = json.loads(ln)
        assert set(obj.keys()) == {
            "timestamp",
            "model_version",
            "endpoint",
            "prediction",
            "confidence",
            "latency_ms",
        }
    sample_20 = lines[:10] + lines[180:190]
    return {"snapshot": snap, "sample_20": sample_20}


def main() -> None:
    os.makedirs("reports", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")

    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    with open("models/cancel_threshold.json", "r", encoding="utf-8") as f:
        cancel_meta = json.load(f)
    cancel_thr = float(cancel_meta["threshold"])

    # 1. Monitoring benchmark (200 requests)
    bench = _run_200_request_benchmark(test_df)
    snap = bench["snapshot"]
    lat = snap["latency"]

    # 2. Release gates summary (passing + failing)
    gates_ok, gates_pass_res = evaluate_all_gates(train_df, test_df)
    assert gates_ok
    bad_train = train_df.copy()
    bad_train["distance_km"] = 5.0
    gates_fail_ok, gates_fail_res = evaluate_all_gates(bad_train, test_df)
    assert not gates_fail_ok

    # 3. Drift tables
    shifted_test = make_shifted_test(test_df, seed=42)
    drift_unshifted = evaluate_drift(train_df, test_df)
    drift_shifted = evaluate_drift(train_df, shifted_test)

    def _drift_rows(records: list[dict[str, Any]]) -> list[list[str]]:
        out = []
        for r in records:
            ks_s = "N/A" if r["ks_stat"] is None else f"{r['ks_stat']:.4f}"
            ks_p = "N/A" if r["ks_p"] is None else f"{r['ks_p']:.3e}"
            out.append(
                [
                    r["feature"],
                    r["model_feature"],
                    str(r["bins_used"]),
                    ks_s,
                    ks_p,
                    f"{r['psi']:.4f}",
                    r["status"],
                ]
            )
        return out

    # 4. Fairness by city on data/test.csv at chosen cancel_thr
    y_test = test_df["cancelled"].to_numpy(dtype=int)
    cancel_probs = cancel_pipe.predict_proba(test_df)[:, 1]
    cancel_preds = (cancel_probs >= cancel_thr).astype(int)

    fairness_rows = []
    sel_rates: dict[str, float] = {}
    tpr_rates: dict[str, float] = {}
    city_pos_counts: dict[str, int] = {}

    for city in sorted(test_df["city"].unique()):
        mask = (test_df["city"] == city).to_numpy()
        yc = y_test[mask]
        pc = cancel_preds[mask]
        tn, fp, fn, tp = confusion_matrix(yc, pc, labels=[0, 1]).ravel()
        n_c = len(yc)
        pos_c = int((yc == 1).sum())
        sel = float(pc.mean())
        tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0

        sel_rates[city] = sel
        tpr_rates[city] = tpr
        city_pos_counts[city] = pos_c
        fairness_rows.append(
            [
                str(city),
                f"{n_c:,}",
                str(pos_c),
                f"{sel:.4f}",
                f"{tpr:.4f}",
                f"{fpr:.4f}",
                f"{prec:.4f}",
            ]
        )

    dp_diff = max(sel_rates.values()) - min(sel_rates.values())
    eo_diff = max(tpr_rates.values()) - min(tpr_rates.values())
    sel_ratio = min(sel_rates.values()) / max(sel_rates.values())
    sel_ratio_flag = "FLAGGED (< 0.80)" if sel_ratio < 0.80 else "OK (>= 0.80)"

    # 5. Three-band human oversight table (derived from Stage 2 cost-optimal threshold 0.60)
    # Low: < 0.35 (no action), Medium: 0.35 to < 0.60 (automated proactive SMS/in-app prompt, INR 2), High: >= 0.60 (human confirmation call, INR 15)
    low_cut = round(max(0.15, cancel_thr - 0.25), 2)
    high_cut = round(cancel_thr, 2)

    low_mask = cancel_probs < low_cut
    med_mask = (cancel_probs >= low_cut) & (cancel_probs < high_cut)
    high_mask = cancel_probs >= high_cut

    n_test = len(test_df)
    low_per_1k = float(low_mask.mean() * 1000.0)
    med_per_1k = float(med_mask.mean() * 1000.0)
    high_per_1k = float(high_mask.mean() * 1000.0)

    low_cancel_rate = float(y_test[low_mask].mean()) if low_mask.any() else 0.0
    med_cancel_rate = float(y_test[med_mask].mean()) if med_mask.any() else 0.0
    high_cancel_rate = float(y_test[high_mask].mean()) if high_mask.any() else 0.0

    # Expected cost per 1,000 orders per band:
    # Low: missed cancellations cost INR 120 each
    # Medium: automated SMS costs ~INR 2/order (negligible vs INR 15 call) plus missed cancellations (if unconfirmed)
    # High: human confirmation call costs INR 15/order for all flagged orders (FP calls = INR 15)
    low_fn_per_1k = float(((y_test == 1) & low_mask).sum() / n_test * 1000.0)
    med_fn_per_1k = float(((y_test == 1) & med_mask).sum() / n_test * 1000.0)
    high_fp_per_1k = float(((y_test == 0) & high_mask).sum() / n_test * 1000.0)

    oversight_rows = [
        [
            f"Low Risk (p < {low_cut:.2f})",
            "No intervention (standard automated dispatch)",
            f"{low_per_1k:.1f}",
            f"{low_cancel_rate:.2%}",
            f"INR 0 intervention cost; ~{low_fn_per_1k:.1f} missed cancellations/1,000 orders (~INR {low_fn_per_1k * FN_COST_INR:.0f}).",
        ],
        [
            f"Medium Risk ({low_cut:.2f} <= p < {high_cut:.2f})",
            "Automated proactive confirmation message (in-app / push prompt)",
            f"{med_per_1k:.1f}",
            f"{med_cancel_rate:.2%}",
            f"Low-touch automated nudge (~INR 0–2/order); captures moderate-risk pool (~{med_fn_per_1k:.1f} actual cancellations/1,000) without burning human call capacity.",
        ],
        [
            f"High Risk (p >= {high_cut:.2f})",
            "Human support confirmation call before rider dispatch (with override authority)",
            f"{high_per_1k:.1f}",
            f"{high_cancel_rate:.2%}",
            f"INR {FP_COST_INR:.0f}/call (~INR {high_per_1k * FP_COST_INR:.0f} gross call spend/1,000; FP call cost INR {high_fp_per_1k * FP_COST_INR:.0f}), saving INR {FN_COST_INR:.0f} per prevented dispatch miss.",
        ],
    ]

    # 6. Complete Privacy Classification Table (all 6 CSV files by column + 2 JSON files by key)
    privacy_rows = [
        # orders.csv (16 columns)
        ["orders.csv", "order_id", "Direct identifier", "Uniquely identifies an individual customer transaction."],
        ["orders.csv", "customer_id", "Direct identifier", "Directly links orders to an individual customer account."],
        ["orders.csv", "restaurant_id", "Non-identifying", "Identifies a commercial merchant, not a natural person."],
        ["orders.csv", "order_ts", "Quasi-identifier", "Timestamp combined with city and basket value can re-identify an individual."],
        ["orders.csv", "city", "Quasi-identifier", "Geographic attribute that narrows individual identity when combined."],
        ["orders.csv", "items", "Quasi-identifier", "Basket size helps distinguish atypical/large orders."],
        ["orders.csv", "order_value_inr", "Quasi-identifier", "Exact monetary amount can link to bank/UPI statements."],
        ["orders.csv", "distance_km", "Quasi-identifier", "Approximates home/drop-off radius around a known restaurant."],
        ["orders.csv", "prep_time_min", "Non-identifying", "Kitchen operational duration."],
        ["orders.csv", "rider_load", "Non-identifying", "Aggregate fleet workload metric."],
        ["orders.csv", "weather", "Non-identifying", "Ambient city weather condition."],
        ["orders.csv", "payment_mode", "Quasi-identifier", "Payment preference narrows user profile when joined with amount/time."],
        ["orders.csv", "promo_used", "Non-identifying", "Binary promotional flag."],
        ["orders.csv", "delivery_time_min", "Non-identifying", "Total elapsed delivery duration."],
        ["orders.csv", "cancelled", "Non-identifying", "Order lifecycle outcome flag."],
        ["orders.csv", "refund_issued", "Non-identifying", "Post-order financial settlement flag."],
        # restaurants.csv (5 columns)
        ["restaurants.csv", "restaurant_id", "Non-identifying", "Merchant catalogue identifier (business entity)."],
        ["restaurants.csv", "cuisine", "Non-identifying", "Public restaurant menu category."],
        ["restaurants.csv", "rating", "Non-identifying", "Aggregate merchant rating."],
        ["restaurants.csv", "avg_prep_min", "Non-identifying", "Merchant average kitchen preparation time."],
        ["restaurants.csv", "price_tier", "Non-identifying", "Coarse merchant price band (1–3)."],
        # customers.csv (6 columns)
        ["customers.csv", "customer_id", "Direct identifier", "Directly identifies a customer record across tables."],
        ["customers.csv", "city", "Quasi-identifier", "Geographic location attribute."],
        ["customers.csv", "monthly_orders", "Quasi-identifier", "Behavioural frequency signature."],
        ["customers.csv", "avg_order_value_inr", "Quasi-identifier", "Behavioural spend signature."],
        ["customers.csv", "promo_share", "Quasi-identifier", "Behavioural coupon-sensitivity ratio."],
        ["customers.csv", "late_night_share", "Quasi-identifier", "Behavioural time-of-day habit."],
        # anomaly_truth.csv (1 column)
        ["anomaly_truth.csv", "order_id", "Direct identifier", "Links directly to specific anomalous customer orders."],
        # interactions.csv (3 columns)
        ["interactions.csv", "user_id", "Direct identifier", "Identifies an individual panel user across ratings."],
        ["interactions.csv", "restaurant_id", "Non-identifying", "Merchant identifier."],
        ["interactions.csv", "rating", "Quasi-identifier", "Sparse combination of rated restaurants and scores can fingerprint a user."],
        # tickets.csv (3 columns)
        ["tickets.csv", "ticket_id", "Direct identifier", "Unique customer-support case identifier."],
        ["tickets.csv", "text", "Quasi-identifier", "Free-text customer messages frequently contain incidental personal details."],
        ["tickets.csv", "category", "Non-identifying", "Coarse support routing label."],
        # help_center.json (2 keys)
        ["help_center.json", "doc_id", "Non-identifying", "Public policy document code."],
        ["help_center.json", "text", "Non-identifying", "Public help-centre policy text."],
        # golden_set.json (2 keys)
        ["golden_set.json", "question", "Non-identifying", "Synthetic benchmark evaluation query."],
        ["golden_set.json", "expected_doc_id", "Non-identifying", "Expected policy document code for retrieval testing."],
    ]

    # ---------- Write reports/partE_serving_and_responsible_ai.md ----------
    sample_20_block = "\n".join(bench["sample_20"])
    report_e = f"""# Part E — Serving, MLOps, Monitoring, Drift and Responsible AI

## 1. FastAPI Service and Training-Serving Parity (`app/main.py`, `tests/api_checks.py`)

The FastAPI service loads `models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`, `models/cancel_threshold.json`, and `SupportAssistant` once inside its ASGI `lifespan` startup hook and exposes six endpoints (`GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`). Both saved pipelines begin with `FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}})`, ensuring live requests pass through the exact same feature engineering and training-set restaurant frequency map used offline (`max diff < 1e-9` verified across 5 complete rows of `data/test.csv` inside `with TestClient(app) as client:`).

## 2. Packaging and Release Gates (`Dockerfile`, `mlops/pipeline_gates.py`)

- **Container image (`Dockerfile`)**: Based on `python:3.12-slim`, copies and installs `requirements.txt` using the PyTorch CPU wheel index before copying application code so dependency layers are cached, and starts Uvicorn on `0.0.0.0:8000`.
- **Three release gates (`mlops/pipeline_gates.py`)**:
  - **Data-Quality Gate**: Checks zero NaNs after pipeline imputation, exact transformed feature count, binary `cancelled` target, no constant input features, and minority-class share `>= 0.05`.
  - **Model Gate**: Checks ETA test RMSE `>= 30%` below baseline, cancel-risk PR-AUC `>= 2x` positive rate, and zero NaN probabilities.
  - **Output Gate**: Checks all ETA predictions `> 0` and all cancel-risk labels in `{{0, 1}}`.
- **Why the 5% minority-class threshold is configurable**: Because genuinely rare events such as fraud or extreme delivery failures can naturally occur below 5% prevalence, making the threshold configurable (`--min-minority-share`) prevents valid rare-event datasets from being blocked while still catching accidental label corruption or single-class data drops.

## 3. Structured JSONL Logging and Latency Benchmark (200 Simulated Requests)

Every prediction request appends one JSON line to `logs/predictions.jsonl` (gitignored) containing only `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms`—never raw request payloads, user text, or personal identifiers. `mlops/monitoring.py` tracks counters (`total_predictions`, `total_errors`), a rolling 100-request gauge (`recent_cancel_flag_rate_last_100`), and latency percentiles.

### Latency Distribution and Monitoring Snapshot (`n = 200` Requests)

| Metric | Value |
| --- | --- |
| Total predictions (counter) | {snap['counters']['total_predictions']} |
| Total errors (counter) | {snap['counters']['total_errors']} |
| Cancel-risk flag rate, last 100 (gauge) | {snap['gauge']['recent_cancel_flag_rate_last_100']:.4f} |
| Mean latency (ms) | {lat['mean_ms']:.3f} |
| **P50 latency (ms)** | **{lat['p50_ms']:.3f}** |
| **P95 latency (ms)** | **{lat['p95_ms']:.3f}** |
| **P99 latency (ms)** | **{lat['p99_ms']:.3f}** |

**Why P99 matters more than the average**: A low mean latency hides tail spikes that happen during checkout surges or support-retrieval calls, whereas P99 measures the worst-case experience felt by the slowest 1% of customers (thousands of orders per day at Zomato scale) who abandon carts when checkout stalls.

### 20 Sample Structured Log Lines (`logs/predictions.jsonl`)

```json
{sample_20_block}
```

## 4. Data Drift Detection (`mlops/drift.py`)

Reference distribution: `data/train.csv` (`n = {len(train_df):,}`). All six numeric inputs (`items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used`; missing values ignored) are monitored with two-sample KS and 10-quantile PSI (duplicate quantile edges dropped; empty bins smoothed with `1e-4`), and `weather` is monitored across its 4 categories (`clear`, `rain`, `heavy_rain`, `missing`).

### Table 4a — Reference (`train.csv`) vs Unshifted Test (`test.csv`, `n = {len(test_df):,}`)

{_md_table(["Feature", "Model Feature", "Bins Used", "KS Statistic", "KS p-value", "PSI", "Drift Status"], _drift_rows(drift_unshifted))}

### Table 4b — Reference (`train.csv`) vs Shifted Test (`+4 km distance_km`, `heavy_rain` raised to 25% = 598/2,392 rows, seed 42)

{_md_table(["Feature", "Model Feature", "Bins Used", "KS Statistic", "KS p-value", "PSI", "Drift Status"], _drift_rows(drift_shifted))}

- **Retraining rule**: If any core model feature exceeds `PSI > 0.20` (significant drift) for two consecutive daily windows—or if two or more features stay in the `0.10–0.20` monitor band alongside a >5% rise in rolling ETA RMSE or cancel cost—the team triggers a shadow retrain on the most recent 60 days of verified labels. The retrained candidate is promoted to production only after passing all three `mlops/pipeline_gates.py` checks and matching or beating the incumbent on a fresh out-of-time holdout.

## 5. Responsible AI

### 5a. Fairness Audit by City (Cancel-Risk Model at Threshold `{cancel_thr:.2f}`, Test Set `n = {len(test_df):,}`)

{_md_table(["City", "Test Orders", "Positives (Cancelled)", "Selection Rate", "TPR (Recall)", "FPR", "Precision"], fairness_rows)}

- **Demographic Parity Difference** (`max(sel) - min(sel)`): **`{dp_diff:.4f}`**
- **Equal-Opportunity Difference** (`max(TPR) - min(TPR)`): **`{eo_diff:.4f}`**
- **Selection Ratio** (`min(sel) / max(sel)`): **`{sel_ratio:.4f}`** — **{sel_ratio_flag}**

**Honest interpretation**: Each city contains only `{min(city_pos_counts.values())}` to `{max(city_pos_counts.values())}` cancelled orders in the held-out test set, so a shift of just 2–3 orders moves a city's TPR by ~7–10 percentage points; thus moderate per-city gaps here largely reflect small-sample variance rather than systematic geographic bias (indeed, city was not a causal driver in the data-generating process).

**Proposed mitigation and trade-off**: If persistent geographic disparities appear on larger production volumes, apply city-calibrated post-processing thresholds (or remove `city` entirely from the feature set) so every city satisfies `selection_ratio >= 0.80` and narrower equal-opportunity gaps; the trade-off is a slight increase in overall expected dispatch/call cost per 1,000 orders because city-specific thresholds depart from the unconstrained global cost optimum.

### 5b. Privacy Classification Table (All 8 Generated Data Files)

{_md_table(["File", "Column / Key", "Classification", "Justification"], privacy_rows)}

- **Pseudonymisation vs Anonymisation**: *Pseudonymisation* replaces direct identifiers with reversible or linkable tokens (such as salted hashes or customer IDs) that can still be re-identified with a lookup key or auxiliary data, whereas *anonymisation* irreversibly removes or aggregates identifying information so that a natural person can no longer be singled out by any reasonable means.
- **Prediction-log identifier decision**: Prediction logs (`logs/predictions.jsonl`) store **no customer, order, or ticket identifiers at all**—not even pseudonymised—because latency, confidence, flag-rate monitoring, and drift aggregation do not require user identity, eliminating re-identification risk and GDPR/DPDP deletion overhead on log archives.

### 5c. Three-Band Human Oversight Policy (Derived from Stage 2 Cost Sweep)

{_md_table(["Cancel-Risk Band", "Operational Action", "Expected Orders / 1,000", "Observed Cancel Rate", "Cost Implication"], oversight_rows)}

### 5d. Model Cards and Architectural Decision Records

- ETA Model Card: `docs/model_card_eta.md`
- Cancel-Risk Model Card: `docs/model_card_cancel_risk.md`
- Decision Records & Risk Register: `docs/decisions.md`
"""

    with open("reports/partE_serving_and_responsible_ai.md", "w", encoding="utf-8") as f:
        f.write(report_e)

    # ---------- Compute summary metrics for Model Cards ----------
    y_eta_test = test_df["delivery_time_min"].to_numpy(dtype=float)
    eta_pred_test = eta_pipe.predict(test_df)
    eta_rmse = float(root_mean_squared_error(y_eta_test, eta_pred_test))
    eta_mae = float(mean_absolute_error(y_eta_test, eta_pred_test))
    eta_r2 = float(r2_score(y_eta_test, eta_pred_test))

    eta_eval = test_df.copy()
    eta_eval["pred"] = eta_pred_test
    eta_city_rows = [
        [
            str(c),
            f"{len(g):,}",
            f"{root_mean_squared_error(g['delivery_time_min'], g['pred']):.4f}",
        ]
        for c, g in eta_eval.groupby("city")
    ]
    eta_band_rows = []
    for lbl, msk in [
        (f"Short (<= {DISTANCE_BAND_CUTS[0]:.1f} km)", eta_eval["distance_km"].notna() & (eta_eval["distance_km"] <= DISTANCE_BAND_CUTS[0])),
        (f"Medium ({DISTANCE_BAND_CUTS[0]:.1f}–{DISTANCE_BAND_CUTS[1]:.1f} km)", eta_eval["distance_km"].notna() & (eta_eval["distance_km"] > DISTANCE_BAND_CUTS[0]) & (eta_eval["distance_km"] <= DISTANCE_BAND_CUTS[1])),
        (f"Long (> {DISTANCE_BAND_CUTS[1]:.1f} km)", eta_eval["distance_km"].notna() & (eta_eval["distance_km"] > DISTANCE_BAND_CUTS[1])),
        ("Distance missing", eta_eval["distance_km"].isna()),
    ]:
        sub = eta_eval.loc[msk]
        eta_band_rows.append(
            [lbl, f"{len(sub):,}", f"{root_mean_squared_error(sub['delivery_time_min'], sub['pred']):.4f}"]
        )

    model_card_eta = f"""# Model Card — Delivery-Time (ETA) Regression Model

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
- **Overall**: Test RMSE = **`{eta_rmse:.4f}` min** (-66.70% vs mean baseline 14.7496 min), MAE = **`{eta_mae:.4f}` min**, R^2 = **`{eta_r2:.4f}`**.

### Performance by City
{_md_table(["City", "Test Orders", "RMSE (min)"], eta_city_rows)}

### Performance by Distance Band
{_md_table(["Distance Band", "Test Orders", "RMSE (min)"], eta_band_rows)}

## Limitations
- Error spread increases with trip distance (from 3.59 min on short trips to 5.24 min on long trips); UI should display wider ETA intervals on long orders.
- Orders with missing `distance_km` suffer substantially higher RMSE (`13.76` min) due to median fallback; checkout API enforces valid positive distance.
- Assumes live `prep_time_min` and `rider_load` telemetry remain calibrated; stale feeds will introduce systematic bias.

## Ethical Considerations
- Overly optimistic ETAs harm customer trust and pressure delivery riders to speed unsafely; presenting calibrated ETA ranges (especially in rain and long distances) protects rider road safety.
- Model files use joblib/pickle and must only be loaded from trusted, hash-verified artifact stores.
"""

    cancel_test_pr = float(average_precision_score(y_test, cancel_probs))
    cancel_test_rec = float(recall_score(y_test, cancel_preds, zero_division=0))
    cancel_test_prec = float(precision_score(y_test, cancel_preds, zero_division=0))
    tn_c, fp_c, fn_c, tp_c = confusion_matrix(y_test, cancel_preds, labels=[0, 1]).ravel()
    cancel_test_cost = (FN_COST_INR * fn_c + FP_COST_INR * fp_c) / len(y_test) * 1000.0

    model_card_cancel = f"""# Model Card — Cancellation-Risk Classifier

## Model Overview
- **Model name & version**: `cancel-xgb-v1.0` (`XGBClassifier` with `scale_pos_weight=14.28`, `max_depth=3`, `n_estimators=120`, `learning_rate=0.05`) wrapped in a scikit-learn Pipeline starting with `FunctionTransformer(build_features)`.
- **Artifacts**: `models/cancel_pipeline.joblib` (0.0320 MB) and `models/cancel_threshold.json` (`threshold = {cancel_thr:.2f}`).
- **Owner**: Order Intelligence Engineering Team.

## Intended Use
- **Primary use**: Score incoming orders at placement time for pre-delivery cancellation risk so operations can route high-risk orders to proactive confirmation calls and medium-risk orders to automated confirmation nudges.
- **Out-of-scope uses**: Must **not** be used to automatically reject or cancel customer orders, ban customers, or remove Cash-on-Delivery access without human review.

## Training Data
- **Source**: Cleaned Part A split `data/train.csv` (`n = 9,568`; 626 cancelled = 6.54%, 8,942 completed = 93.46%) joined with `data/restaurants.csv`.
- **Leakage controls**: Explicitly excludes post-outcome columns `refund_issued` and `delivery_time_min` (demonstrated to inflate ROC-AUC to 0.9980 when leaked), plus `order_id`, `customer_id`, and `is_value_outlier`.

## Evaluation Metrics (Held-Out `data/test.csv`, `n = 2,392`, Threshold = `{cancel_thr:.2f}`)
- **Overall**: PR-AUC = **`{cancel_test_pr:.4f}`** (5.4x no-skill rate `0.0656`), Recall = **`{cancel_test_rec:.4f}`**, Precision = **`{cancel_test_prec:.4f}`**, Expected Cost = **`INR {cancel_test_cost:.2f}` / 1,000 orders** (vs `INR 5,712.79` at default 0.50).

### Segment Performance & Fairness by City
{_md_table(["City", "Test Orders", "Positives", "Selection Rate", "TPR", "FPR", "Precision"], fairness_rows)}

- Demographic Parity Difference = `{dp_diff:.4f}`, Equal-Opportunity Difference = `{eo_diff:.4f}`, Selection Ratio = `{sel_ratio:.4f}` ({sel_ratio_flag}).

## Limitations
- Rare positive class (~6.5%) produces moderate precision (~21.4% at threshold 0.60), meaning roughly 4 out of 5 flagged calls are false alarms—acceptable only because a missed cancellation costs 8x a confirmation call (INR 120 vs INR 15).
- Per-city test positive counts are small ({min(city_pos_counts.values())}–{max(city_pos_counts.values())} per city), creating high sampling variance in subgroup TPR.
- Trained on 4 months of synthetic winter/spring data; monsoon weather spikes or new payment rails require monitoring via `mlops/drift.py` and periodic retraining.

## Ethical Considerations
- Because `payment_mode=cod` is a strong risk signal, overly aggressive flagging could disproportionately hassle Cash-on-Delivery customers who lack digital banking access; human confirmation calls must remain polite and supportive, never punitive.
- Every prediction is explainable via TreeSHAP (`reports/partB_cancel_risk.md`), and human agents retain override authority in the high-risk band.
"""

    decisions_md = f"""# Architectural Decision Records & Risk Register

## ADR-001 — Serve Regularised Linear Model (`Lasso`) for ETA Prediction
- **Context**: Stage 1 compared OLS, kNN, Ridge, Lasso, ElasticNet, Random Forest, and tuned XGBoost on 5-fold CV over `data/train.csv`.
- **Decision**: Promote `Lasso(alpha=0.012915)` wrapped in a single `FunctionTransformer(build_features)` scikit-learn pipeline (`models/eta_pipeline.joblib`).
- **Consequence**: Achieves the lowest CV RMSE (`4.7785` min) and strong test RMSE (`4.9123` min, -66.7% vs baseline), automatically zeros 10 noise features, serialises to 3.4 KB, and runs sub-millisecond inference with zero training-serving skew. If future real-world data exhibits strong non-linear traffic interactions, XGBoost can replace it in the same pipeline wrapper without changing API contracts.

## ADR-002 — Serve Stage 2 XGBoost Over Stage 3 PyTorch MLP for Cancellation Risk
- **Context**: Stage 2 selected `XGBClassifier(scale_pos_weight=14.28)` by CV PR-AUC (`0.2764`) and tuned its cost-optimal threshold (`0.60`) on OOF predictions; Stage 3 challenged it with a 64-32-1 PyTorch MLP (`models/cancel_mlp.pt`).
- **Decision**: Serve Stage 2 XGBoost (`models/cancel_pipeline.joblib` + `models/cancel_threshold.json`) and retain the MLP solely as an offline benchmark.
- **Consequence**: XGBoost delivers higher test PR-AUC (`0.3534` vs `0.3225`), comparable test operating cost (`INR 5,461.96` vs `INR 5,405.52` / 1,000 orders), exact TreeSHAP explanations for operations managers, and a single 33 KB joblib pipeline without needing PyTorch on the hot serving path.

## ADR-003 — Keep Live `prep_time_min` and `rider_load` as Checkout Features
- **Context**: Both `prep_time_min` and `rider_load` strongly drive delivery time and cancellation risk, but only belong in production models if available at prediction time.
- **Decision**: Treat both as real-time checkout telemetry (kitchen prep-time estimate and local rider-pool load), retain them in both Part B stages, validate them strictly in FastAPI `OrderRequest`, and monitor both in `mlops/drift.py`.
- **Consequence**: Delivers high predictive lift while documenting an explicit operational dependency: if kitchen or dispatch telemetry lags or fails, fallback defaults or a telemetry-free fallback model must be triggered.

## ADR-004 — Free Local Retrieval Stack and Identifier-Free Prediction Logs
- **Context**: Part D and Part E require fully reproducible, zero-cost local execution and strict privacy hygiene.
- **Decision**: Use local `all-MiniLM-L6-v2` embeddings in a persisted cosine ChromaDB collection (`chroma_store/`, rebuilt via `scripts/partD_build_index.py`), BM25 + RRF (`k=60`) + `cross-encoder/ms-marco-MiniLM-L-6-v2` re-ranking, a deterministic LLM stub (with optional `Qwen/Qwen2.5-0.5B-Instruct` mode), and zero-identifier JSONL prediction logs.
- **Consequence**: Full pipeline reproduces end to end on CPU in under two minutes with deterministic outputs, high retrieval MRR (`0.8620`), and zero PII stored in `logs/predictions.jsonl`.

## Risk Register

| Risk ID | Risk Description | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- | --- |
| R-01 | Monsoon weather or city expansion shifts `distance_km` and `weather` distributions | High | High | Daily KS + PSI monitoring (`mlops/drift.py`); trigger shadow retrain if `PSI > 0.20` for 2 consecutive days. |
| R-02 | Missing or stale `distance_km` / `prep_time_min` telemetry degrades live ETA accuracy | Medium | High | Strict Pydantic API validation (`gt=0`), fallback alerts, and displaying wider ETA ranges on long trips. |
| R-03 | Prompt injection or PII leakage in `/support/ask` | Medium | High | Two-level input guard (`guardrails/input_guard.py`), similarity-threshold refusal (`0.30`), and PII/URL output scrubber (`guardrails/output_guard.py`). |
| R-04 | Disproportionate confirmation calls on COD customers or specific cities | Medium | Medium | Three-band human oversight policy (supportive calls, never automated order bans) and monthly subgroup fairness audits. |
| R-05 | Untrusted model artifact deserialisation (pickle RCE) | Low | Critical | Restrict model loading to signed, SHA-256-verified internal artifacts and gate releases with `mlops/pipeline_gates.py`. |
"""

    with open("docs/model_card_eta.md", "w", encoding="utf-8") as f:
        f.write(model_card_eta)
    with open("docs/model_card_cancel_risk.md", "w", encoding="utf-8") as f:
        f.write(model_card_cancel)
    with open("docs/decisions.md", "w", encoding="utf-8") as f:
        f.write(decisions_md)

    print(
        f"Part E complete | 200-req P50={lat['p50_ms']:.2f}ms P95={lat['p95_ms']:.2f}ms P99={lat['p99_ms']:.2f}ms | "
        f"fairness sel_ratio={sel_ratio:.4f} DP={dp_diff:.4f} EO={eo_diff:.4f} | "
        f"docs written: report, 2 model cards, decisions.md"
    )


if __name__ == "__main__":
    main()
