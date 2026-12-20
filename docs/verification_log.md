# End-to-End Fresh-Clone Verification Log

Executed on `2026-12-20` in a clean `git clone --branch main` checkout using Python `3.12.13` with pinned `requirements.txt`.

## 0. Fresh Clone from main

```bash
$ git clone --branch main <repo-url> zomato-fresh-clone && cd zomato-fresh-clone
```

Exit code: `0`

```text

```

## 1. Part 0 — Synthetic Data Generation

```bash
$ python data/generate_data.py
```

Exit code: `0`

```text
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

## 2. Part A — Data Cleaning, Split, NumPy Audit, and Hypothesis Tests

```bash
$ PYTHONPATH=. python scripts/partA_clean_and_audit.py
```

Exit code: `0`

```text
Part A complete | cleaned_rows=11960 | train=9568 | test=2392 | train_outliers=124 | test_outliers=30 | numpy_max_diff=1.42e-14
```

## 3. Part B Stage 1 — Delivery-Time (ETA) Regression Model

```bash
$ PYTHONPATH=. python scripts/partB_eta_model.py
```

Exit code: `0`

```text
Linear design matrix rank check: rank=33, expected_cols_plus_intercept=33
Part B Stage 1 complete | winner=Lasso | cv_rmse=4.7785 | test_rmse=4.9123 (baseline=14.7496, -66.7%) | artifact_mb=0.0033 | sha256=42c459c84dca...
```

## 4. Part B Stage 2 — Cancellation-Risk Classifier, Cost Threshold, and SHAP

```bash
$ PYTHONPATH=. python scripts/partB_cancel_risk.py
```

Exit code: `0`

```text
Hand-metric assertion passed (LogReg default): precision=0.650000, recall=0.082803, f1=0.146893
Hand-metric assertion passed (LogReg balanced): precision=0.162857, recall=0.726115, f1=0.266044
Root Gini assertion passed: hand=0.122291609574, sklearn=0.122291609574
SHAP additivity assertions passed for all 3 test orders (max diff < 1e-4).
Part B Stage 2 complete | winner=(e) XGBoost (scale_pos_weight) | cv_pr_auc=0.2764 | best_thr=0.60 | test_cost=5461.96 INR/1000 (vs 0.50: 5712.79) | test_pr_auc=0.3534 | artifact_mb=0.0320
```

## 5. Part B Stage 3 — PyTorch Neural-Network Challenger

```bash
$ PYTHONPATH=. python scripts/partB_neural_challenger.py
```

Exit code: `0`

```text
MLP parameter check passed | in_features=37 | formula=4737 | actual=4737
Checkpoint reload assertion passed | max_logit_diff=0.00e+00
Part B Stage 3 complete | best_epoch=6/14 | mlp_test_pr_auc=0.3225 (s2=0.3534) | mlp_test_cost=5405.52 (s2=5461.96) | rec_words=105
```

## 6. Part C — Customer Segmentation, Anomaly Detection, and Recommender

```bash
$ PYTHONPATH=. python scripts/partC_customer_intelligence.py
```

Exit code: `0`

```text
Part C complete | K=3 (Dunn=0.3342) | anom_best=Z-score (|z| > 3) (F1=1.0000) | CF_RMSE=1.0055 (global=1.1751) | u1=[71, 58, 56, 46, 6] u2=[42, 68, 10, 8, 59] u3=[1, 11, 12, 13, 14]
```

## 7. Part D — Rebuild Persisted Cosine ChromaDB Index

```bash
$ PYTHONPATH=. python scripts/partD_build_index.py
```

Exit code: `0`

```text
Chroma index built | collection=help_center_policies | count=18 | dim=384 | max_norm_err=5.96e-08 | max_len_text=130 | max_len_indexed=142 | chunks=18
Metadata-filtered query ({'category': 'RF'}): How long does a refund take for a cancelled order?
  - ZPOL-RF-02 (cat=RF, sim=0.6663): ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.
  - ZPOL-RF-01 (cat=RF, sim=0.5380): ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app.
  - ZPOL-RF-03 (cat=RF, sim=0.5130): ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value.
```

## 8. Part D — Ticket Triage, Retrieval Benchmark, Guardrails, and Judge

```bash
$ PYTHONPATH=. python scripts/partD_support_assistant.py
```

Exit code: `0`

```text
Few-shot text-disjointness assertion passed (6 examples, 0 overlaps).
Part D complete | triage_zs=0.80 fs=1.00 | rerank_MRR=0.8620 Hit@3=0.8750 | rag_thr=0.30 (comb=0.9583) | judge_acc_mean=4.31 | human_MAD=0.500
```

## 9. Part E — API Parity, Validation, and Guardrail Checks

```bash
$ PYTHONPATH=. python tests/api_checks.py
```

Exit code: `0`

```text
API checks PASSED | endpoints=6/6 (200) | invalid_items=422 | max_eta_diff=7.11e-15 | max_cancel_diff=0.00e+00 | support_ok=True | injection_refused=True
```

## 10. Part E — Release Gates (Passing Run)

```bash
$ PYTHONPATH=. python mlops/pipeline_gates.py
```

Exit code: `0`

```text
[PASS] Data-Quality Gate
       - All data checks passed: 0 NaNs after imputation, 32 transformed features, binary target with minority share 0.0654 >= 0.05, no constant features.
[PASS] Model Gate
       - Model checks passed: ETA RMSE=4.9123 (-66.70% vs baseline 14.7496), cancel PR-AUC=0.3534 (>= 2x 0.0656), 0 NaN probabilities.
[PASS] Output Gate
       - Output checks passed: all 2392 ETA predictions > 0 (min=19.24 min), cancel labels strictly in {0, 1} (416 flagged at threshold 0.60).
All three release gates PASSED -> exiting with status 0.
```

## 11. Part E — Release Gates (Deliberate Failing Run)

```bash
$ PYTHONPATH=. python mlops/pipeline_gates.py --fail-demo
```

Exit code: `1`

```text
Running deliberate FAIL demo: setting 'distance_km' constant (= 5.0) in training copy...
[FAIL] Data-Quality Gate
       - Constant feature column(s) detected: ['distance_km'].
[PASS] Model Gate
       - Model checks passed: ETA RMSE=4.9123 (-66.70% vs baseline 14.7496), cancel PR-AUC=0.3534 (>= 2x 0.0656), 0 NaN probabilities.
[PASS] Output Gate
       - Output checks passed: all 2392 ETA predictions > 0 (min=19.24 min), cancel labels strictly in {0, 1} (416 flagged at threshold 0.60).
Release gate check FAILED -> exiting with status 1.
```

## 12. Part E — Data Drift Detection (KS + PSI, Unshifted and Shifted)

```bash
$ PYTHONPATH=. python mlops/drift.py
```

Exit code: `0`

```text
Drift check (train vs unshifted test):
  items                    | bins= 6 | KS=0.0080 (p=1)           | PSI=0.0007 | no drift
  order_value_inr          | bins=10 | KS=0.0133 (p=0.886)       | PSI=0.0017 | no drift
  distance_km              | bins=10 | KS=0.0142 (p=0.847)       | PSI=0.0031 | no drift
  prep_time_min            | bins=10 | KS=0.0144 (p=0.832)       | PSI=0.0030 | no drift
  rider_load               | bins= 5 | KS=0.0048 (p=1)           | PSI=0.0009 | no drift
  promo_used               | bins= 1 | KS=0.0080 (p=1)           | PSI=0.0000 | no drift
  weather (4 categories)   | bins= 4 | KS=N/A                    | PSI=0.0007 | no drift

Drift check (train vs shifted test: +4 km distance, 25% heavy_rain):
  items                    | bins= 6 | KS=0.0080 (p=1)           | PSI=0.0007 | no drift
  order_value_inr          | bins=10 | KS=0.0133 (p=0.886)       | PSI=0.0017 | no drift
  distance_km              | bins=10 | KS=0.6178 (p=3.41e-321)   | PSI=4.8945 | significant drift
  prep_time_min            | bins=10 | KS=0.0144 (p=0.832)       | PSI=0.0030 | no drift
  rider_load               | bins= 5 | KS=0.0048 (p=1)           | PSI=0.0009 | no drift
  promo_used               | bins= 1 | KS=0.0080 (p=1)           | PSI=0.0000 | no drift
  weather (4 categories)   | bins= 4 | KS=N/A                    | PSI=0.2326 | significant drift
```

## 13. Part E — 200-Request Latency Benchmark, Fairness, Privacy, and Docs

```bash
$ PYTHONPATH=. python scripts/partE_mlops_and_rai.py
```

Exit code: `0`

```text
Part E complete | 200-req P50=5.34ms P95=44.78ms P99=48.61ms | fairness sel_ratio=0.7816 DP=0.0429 EO=0.1703 | docs written: report, 2 model cards, decisions.md
```

## 14. Structured JSONL Prediction Logs (20 Sample Lines of 200 Total)

`logs/predictions.jsonl` is listed in `.gitignore` and verified to contain zero PII or raw request bodies:

```json
{"timestamp": "2026-12-20T08:08:06.685457+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 49.421949, "confidence": 1.0, "latency_ms": 55.474}
{"timestamp": "2026-12-20T08:08:06.694647+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.177802, "latency_ms": 6.5678}
{"timestamp": "2026-12-20T08:08:06.702094+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 56.967229, "confidence": 1.0, "latency_ms": 5.2782}
{"timestamp": "2026-12-20T08:08:06.708927+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.674481, "latency_ms": 5.2396}
{"timestamp": "2026-12-20T08:08:06.716101+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 58.781395, "confidence": 1.0, "latency_ms": 5.2565}
{"timestamp": "2026-12-20T08:08:06.722935+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.173976, "latency_ms": 5.3015}
{"timestamp": "2026-12-20T08:08:06.730152+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 35.395724, "confidence": 1.0, "latency_ms": 5.3783}
{"timestamp": "2026-12-20T08:08:06.737088+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.080097, "latency_ms": 5.2833}
{"timestamp": "2026-12-20T08:08:06.743926+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 58.53438, "confidence": 1.0, "latency_ms": 5.2042}
{"timestamp": "2026-12-20T08:08:06.751689+00:00", "model_version": "cancel-xgb-v1.0", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.883362, "latency_ms": 5.5534}
{"timestamp": "2026-12-20T08:08:08.032947+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "ZPOL-RF-02", "confidence": 0.672474, "latency_ms": 51.8614}
{"timestamp": "2026-12-20T08:08:08.083653+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "ZPOL-DL-01", "confidence": 0.453065, "latency_ms": 48.5815}
{"timestamp": "2026-12-20T08:08:08.130666+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "ZPOL-PY-02", "confidence": 0.474071, "latency_ms": 45.083}
{"timestamp": "2026-12-20T08:08:08.180447+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "ZPOL-GC-04", "confidence": 0.43711, "latency_ms": 47.9657}
{"timestamp": "2026-12-20T08:08:08.189674+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "refused", "confidence": 0.126502, "latency_ms": 7.2626}
{"timestamp": "2026-12-20T08:08:08.236309+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "ZPOL-RF-02", "confidence": 0.672474, "latency_ms": 45.0743}
{"timestamp": "2026-12-20T08:08:08.285214+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "ZPOL-DL-01", "confidence": 0.453065, "latency_ms": 47.0089}
{"timestamp": "2026-12-20T08:08:08.329608+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "ZPOL-PY-02", "confidence": 0.474071, "latency_ms": 42.4407}
{"timestamp": "2026-12-20T08:08:08.375670+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "ZPOL-GC-04", "confidence": 0.43711, "latency_ms": 44.2839}
{"timestamp": "2026-12-20T08:08:08.383040+00:00", "model_version": "support-rag-v1.0", "endpoint": "/support/ask", "prediction": "refused", "confidence": 0.126502, "latency_ms": 5.6182}
```

## 15. Live API Serving Verification (Local Uvicorn + Docker Note)

On this machine, the Docker daemon socket (`/var/run/docker.sock`) denies non-root user access (`permission denied while trying to connect to the docker API at unix:///var/run/docker.sock`), so the `docker build` / `docker run` commands could not be executed locally. `Dockerfile` and `.dockerignore` are committed for inspection, and the exact same Uvicorn service was started and verified live against `/health` inside the fresh clone:

```bash
$ PYTHONPATH=. uvicorn app.main:app --host 127.0.0.1 --port 8765 &
$ curl -s http://127.0.0.1:8765/health
```

```json
{"status":"ok"}
```

## 16. Model Artifact Size Verification (All < 25 MB)

- `cancel_mlp.pt`: `0.0243 MB` (`25,461` bytes)
- `cancel_pipeline.joblib`: `0.0320 MB` (`33,573` bytes)
- `cancel_threshold.json`: `0.0003 MB` (`295` bytes)
- `eta_pipeline.joblib`: `0.0033 MB` (`3,458` bytes)
- `rag_threshold.json`: `0.0001 MB` (`143` bytes)
