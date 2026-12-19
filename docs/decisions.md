# Architectural Decision Records & Risk Register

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
