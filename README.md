# Zomato Order Intelligence Platform

End-to-end, reproducible machine-learning and AI engineering platform covering data auditing, delivery-time (ETA) regression, cost-sensitive cancellation-risk classification with a PyTorch neural challenger, customer intelligence (segmentation, anomaly detection, and item-based recommendation), a guarded retrieval-augmented support assistant, and a served, gated, monitored FastAPI service.

All data in this repository is synthetic and generated deterministically by `data/generate_data.py` (seed `2026`); no real Zomato data, policy, or system is involved.

## System Data Flow

`Part A` cleans, validates, and splits raw `orders.csv` into leakage-free train/test files (`data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, `data/test_imputed.csv`). `Part B` trains the ETA regression pipeline (`models/eta_pipeline.joblib`), the cancellation-risk classifier (`models/cancel_pipeline.joblib`) with its cost-optimal threshold (`models/cancel_threshold.json`), and a PyTorch MLP challenger (`models/cancel_mlp.pt`) on that exact split. `Part C` performs K-Means segmentation + PCA on `customers.csv`, abnormal-basket detection against `anomaly_truth.csv`, and item-based collaborative filtering on `interactions.csv`. `Part D` builds ticket triage, a persisted cosine ChromaDB index (`chroma_store/`), hybrid RRF + cross-encoder retrieval, similarity-threshold refusal (`models/rag_threshold.json`), input/output guardrails, and a 5-dimension evaluation judge. `Part E` serves the Part B models and Part D assistant behind FastAPI (`app/main.py`) with training-serving parity (`< 1e-9`), release gates, JSONL monitoring, KS/PSI drift checks, fairness/privacy audits, model cards, and ADRs.

## Repository Layout

```text
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/         generate_data.py, 8 generated files, Part A splits (train/test + imputed), oos_questions.json
src/          cleaning.py  features.py  intelligence.py
scripts/      partA_clean_and_audit.py  partB_eta_model.py  partB_cancel_risk.py
              partB_neural_challenger.py  partC_customer_intelligence.py
              partD_build_index.py  partD_support_assistant.py  partE_mlops_and_rai.py
reports/      partA_data_audit.md  partB_eta_model.md  partB_cancel_risk.md
              partB_neural_challenger.md  partC_customer_intelligence.md
              partD_support_assistant.md  partE_serving_and_responsible_ai.md
experiments/  experiment_log.csv
models/       eta_pipeline.joblib  cancel_pipeline.joblib  cancel_threshold.json
              cancel_mlp.pt  rag_threshold.json
prompts/      triage_zero_shot.txt  triage_few_shot.txt  rag_answer.txt  judge_rubric.txt
app/          main.py  assistant.py
guardrails/   input_guard.py  output_guard.py
mlops/        pipeline_gates.py  monitoring.py  drift.py
tests/        api_checks.py
docs/         verification_log.md  model_card_eta.md  model_card_cancel_risk.md  decisions.md
logs/         predictions.jsonl (gitignored; written at runtime)
chroma_store/ persisted cosine Chroma collection (gitignored; rebuilt by scripts/partD_build_index.py)
```

## Data Dictionary

### `data/orders.csv` (Raw, Deliberately Dirty — 12,400 Rows)

| Column | Type / Values | Meaning |
| --- | --- | --- |
| `order_id` | integer | Unique order identifier (400 exact duplicate rows exist in raw file). |
| `customer_id` | integer | Foreign key joining to `data/customers.csv`. |
| `restaurant_id` | integer | Foreign key joining to `data/restaurants.csv`. |
| `order_ts` | text (mixed formats) | Order timestamp stored in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`). |
| `city` | text | Delivery city (`Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Pune`) with raw case, spacing, and `"Bangalore"` variants. |
| `items` | integer | Number of items in basket (25 raw rows contain impossible `0`). |
| `order_value_inr` | numeric / text | Basket value in Indian Rupees (1,200 raw rows stored as text like `INR 1,240`; 120 injected large baskets). |
| `distance_km` | float | Restaurant-to-customer travel distance in km (4% missing; 15 impossible `-1.0` rows). |
| `prep_time_min` | float | Kitchen preparation time in minutes (3% missing); treated as live checkout estimate. |
| `rider_load` | float / integer | Active orders assigned to the nearby/assigned rider pool (3% missing); treated as live checkout load. |
| `weather` | text | `clear`, `rain`, `heavy_rain`, or literal `"NA"` (240 rows converted to missing in cleaning Step 2). |
| `payment_mode` | text | `upi`, `card`, `cod`, or `wallet`. |
| `promo_used` | binary (`0`/`1`) | Whether a promotional coupon was applied. |
| `delivery_time_min` | float | Target of Part B Stage 1 (actual delivery duration in minutes; excluded from Stage 2 as leaky). |
| `cancelled` | binary (`0`/`1`) | Target of Part B Stages 2 and 3 (~6.53% positive rate). |
| `refund_issued` | binary (`0`/`1`) | Post-outcome refund flag (deliberately leaky; demonstrated then excluded in Stage 2). |

### Other Data Files

| File | Schema and Role |
| --- | --- |
| `data/restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3); 240 restaurants joined in Part A and `src/features.py`. |
| `data/customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`; 1,800 customers across 3 latent segments (Part C). |
| `data/interactions.csv` | `user_id`, `restaurant_id`, `rating` (1 to 5); 19,694 ratings over 3,000 panel users x 80 restaurants (~91.79% sparse; `user_id` is separate from `customers.csv`). |
| `data/tickets.csv` | `ticket_id`, `text`, `category` (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`); 600 support tickets (Part D). |
| `data/help_center.json` | 18 policy documents (`doc_id`, `text`) indexed as `"<doc_id>: <text>"` in Part D. |
| `data/golden_set.json` | 16 evaluation questions (`question`, `expected_doc_id`) for Part D retrieval, threshold sweep, and judge evaluation. |
| `data/anomaly_truth.csv` | `order_id` of the 120 orders with injected abnormal baskets (25–39 items, INR 14,000–40,000); used strictly for scoring anomaly detectors in Part C. |
| `data/oos_questions.json` | 8 out-of-scope questions (4 near-domain, 4 far-domain) authored for the Part D similarity-threshold sweep. |

## Free-Path Stack Choices

- **Python & core stack**: Python `3.12.13` with pinned versions in `requirements.txt` (`numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `scikit-learn==1.10.0`, `imbalanced-learn==0.14.2`, `xgboost==3.4.1`, `shap==0.54.1`, `torch==2.16.0+cpu`, `fastapi==0.168.3`, `uvicorn==0.58.0`, `chromadb==1.5.9`, `sentence-transformers==6.3.0`, `transformers==5.27.1`, `rank-bm25==0.2.2`, `langchain-text-splitters==1.2.0`, `httpx==0.29.0`, `httpx2==2.18.1`).
- **Embedding model**: Local `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional unit-normalised embeddings) in a persisted cosine `ChromaDB` collection (`chroma_store/`).
- **Cross-encoder re-ranker**: Local `cross-encoder/ms-marco-MiniLM-L-6-v2` re-ranking the top-10 hybrid RRF candidates.
- **Language model / stub**: Deterministic local stub (rule/few-shot lexicon for ticket triage, verbatim top-policy grounded answer, intent-pattern Level-2 security classifier, and content-overlap 5-dimension rubric judge) for fast, deterministic CPU execution; an optional `Qwen/Qwen2.5-0.5B-Instruct` Hugging Face path (`do_sample=False`) is also implemented in `app/assistant.py` behind `ZOMATO_USE_QWEN=1`.
- **Docker**: `Dockerfile` and `.dockerignore` are committed and ready for build/run; on this local development host, non-root access to `/var/run/docker.sock` is restricted, so the API was verified live via local Uvicorn and `TestClient(app)` as documented in `docs/verification_log.md`.

## End-to-End Reproduction Commands

Run every command from the repository root using a Python 3.12 environment with `requirements.txt` installed:

| Order | Command | Reference One-Line Output |
| --- | --- | --- |
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` (plus 2 summary lines) |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `Part A complete \| cleaned_rows=11960 \| train=9568 \| test=2392 \| train_outliers=124 \| test_outliers=30 \| numpy_max_diff=1.42e-14` |
| 3 | `PYTHONPATH=. python scripts/partB_eta_model.py` | `Part B Stage 1 complete \| winner=Lasso \| cv_rmse=4.7785 \| test_rmse=4.9123 (baseline=14.7496, -66.7%) \| artifact_mb=0.0033` |
| 4 | `PYTHONPATH=. python scripts/partB_cancel_risk.py` | `Part B Stage 2 complete \| winner=(e) XGBoost (scale_pos_weight) \| cv_pr_auc=0.2764 \| best_thr=0.60 \| test_cost=5461.96 INR/1000 (vs 0.50: 5712.79)` |
| 5 | `PYTHONPATH=. python scripts/partB_neural_challenger.py` | `Part B Stage 3 complete \| best_epoch=6/14 \| mlp_test_pr_auc=0.3225 (s2=0.3534) \| mlp_test_cost=5405.52 (s2=5461.96) \| rec_words=105` |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `Part C complete \| K=3 (Dunn=0.3342) \| anom_best=Z-score (\|z\| > 3) (F1=1.0000) \| CF_RMSE=1.0055 (global=1.1751) \| u1=[71, 58, 56, 46, 6] u2=[42, 68, 10, 8, 59] u3=[1, 11, 12, 13, 14]` |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | `Chroma index built \| collection=help_center_policies \| count=18 \| dim=384 \| max_norm_err=5.96e-08 \| max_len_text=130 \| max_len_indexed=142 \| chunks=18` |
| 8 | `PYTHONPATH=. python scripts/partD_support_assistant.py` | `Part D complete \| triage_zs=0.80 fs=1.00 \| rerank_MRR=0.8620 Hit@3=0.8750 \| rag_thr=0.30 (comb=0.9583) \| judge_acc_mean=4.31 \| human_MAD=0.500` |
| 9 | `PYTHONPATH=. python tests/api_checks.py` | `API checks PASSED \| endpoints=6/6 (200) \| invalid_items=422 \| max_eta_diff=7.11e-15 \| max_cancel_diff=0.00e+00 \| support_ok=True \| injection_refused=True` |
| 10 | `PYTHONPATH=. python mlops/pipeline_gates.py` | `All three release gates PASSED -> exiting with status 0.` |
| 11 | `PYTHONPATH=. python mlops/pipeline_gates.py --fail-demo` | `Release gate check FAILED -> exiting with status 1.` |
| 12 | `PYTHONPATH=. python mlops/drift.py` | Unshifted test: all `no drift`; shifted test: `distance_km PSI=4.8945`, `weather PSI=0.2326` (`significant drift`). |
| 13 | `PYTHONPATH=. python scripts/partE_mlops_and_rai.py` | `Part E complete \| 200-req P50=5.36ms P95=43.58ms P99=45.93ms \| fairness sel_ratio=0.7816 DP=0.0429 EO=0.1703` |

## Running the API Locally

1. Install dependencies in Python 3.12: `pip install -r requirements.txt`
2. Rebuild the gitignored Chroma index (required for `/support/ask`): `PYTHONPATH=. python scripts/partD_build_index.py`
3. Start the FastAPI server:
   ```bash
   PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
4. Verify health: `curl -s http://127.0.0.1:8000/health` returns `{"status":"ok"}`.
5. On a host with Docker daemon access:
   ```bash
   docker build -t zomato-order-intel:latest .
   docker run --rm -p 8000:8000 zomato-order-intel:latest
   ```
   (Because `chroma_store/` is gitignored and excluded from `.dockerignore`, `/support/ask` inside a clean container returns the standard refusal message with `refused: true` until the index is built or mounted; `/health`, `/info`, `/predict/eta`, and `/predict/cancel-risk` work out of the box.)
