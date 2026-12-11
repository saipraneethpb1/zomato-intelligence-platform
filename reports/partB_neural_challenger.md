# Part B, Stage 3 — Neural-Network Challenger (PyTorch)

## 1. Architecture and Parameter Count Verification

- **Preprocessing**: Same Stage 2 feature pipeline (`build_features` + numeric median imputation/standardisation + full one-hot encoding), fitted strictly on the 80% stratified sub-training split (`n = 7,654`) and converted to dense `float32` arrays (`in_features = 37`).
- **Model (`CancelRiskMLP`)**:
  - `Linear(37, 64)` -> `BatchNorm1d(64)` -> `ReLU`
  - `Linear(64, 32)` -> `BatchNorm1d(32)` -> `ReLU`
  - `Linear(32, 1)` (raw logit output; no BatchNorm or ReLU)
  - All linear layers initialised with He (`kaiming_normal_`, `nonlinearity="relu"`) and zero biases.
- **Parameter count verification**:
  - By formula: `(37 * 64 + 64) + (2 * 64) + (64 * 32 + 32) + (2 * 32) + (32 * 1 + 1)` = **`4,737`**
  - By `sum(p.numel() for p in model.parameters())`: **`4,737`**
  - Assertion `formula == actual`: **PASSED**.

## 2. Training Configuration and Epoch Log

- **Loss**: `BCEWithLogitsLoss(pos_weight=14.28)`
- **Optimiser**: `Adam(lr=0.001)` with `DataLoader(batch_size=256, shuffle=True)` executing the five standard batch steps (`zero_grad -> forward -> loss -> backward -> step`) and `torch.no_grad()` during validation.
- **Scheduler**: `ReduceLROnPlateau(mode="max", factor=0.5, patience=2, min_lr=1e-5)` stepping on validation PR-AUC.
- **Early stopping**: Monitored validation PR-AUC (`patience = 8`, cap `60` epochs); best epoch = **`6`** (val PR-AUC = `0.2707`), training stopped at epoch **`14`**.

| Epoch | Train Loss | Val PR-AUC | Learning Rate |
| --- | --- | --- | --- |
| 1 | 1.36357 | 0.1613 | 0.001000 |
| 2 | 1.16356 | 0.2102 | 0.001000 |
| 3 | 1.10209 | 0.2246 | 0.001000 |
| 4 | 1.06535 | 0.2382 | 0.001000 |
| 5 | 1.03916 | 0.2516 | 0.001000 |
| 6 (best) | 1.01687 | 0.2707 | 0.001000 |
| 7 | 0.99340 | 0.2665 | 0.001000 |
| 8 | 0.97382 | 0.2698 | 0.001000 |
| 9 | 0.95493 | 0.2664 | 0.001000 |
| 10 | 0.93754 | 0.2676 | 0.000500 |
| 11 | 0.93816 | 0.2685 | 0.000500 |
| 12 | 0.91915 | 0.2640 | 0.000500 |
| 13 | 0.91273 | 0.2639 | 0.000250 |
| 14 | 0.91086 | 0.2662 | 0.000250 |

- **Checkpoint reload verification**: Saved best weights to `models/cancel_mlp.pt` (`0.0243 MB`), reloaded into a fresh `CancelRiskMLP(37)`, and verified maximum absolute validation logit difference = **`0.00e+00`** (`< 1e-6` passed).

## 3. Head-to-Head Test-Set Comparison (Same Test Orders, `n = 2,392`)

Each model's threshold was chosen strictly without using the test set (Stage 2 on training OOF predictions; Stage 3 on the 20% stratified validation split, best val cost = `INR 5321.32` per 1,000 orders at threshold `0.62`).

| Model | Chosen Threshold | Test PR-AUC | Test Recall | Test Precision | Test Cost (INR / 1,000) |
| --- | --- | --- | --- | --- | --- |
| Stage 2 Winner ((e) XGBoost (scale_pos_weight)) | 0.60 | 0.3534 | 0.5669 | 0.2139 | 5461.96 |
| Stage 3 PyTorch MLP (64-32-1) | 0.62 | 0.3225 | 0.5669 | 0.2187 | 5405.52 |

## 4. Production Serving Recommendation (105 words)

Serve the Stage 2 XGBoost pipeline (`models/cancel_pipeline.joblib`) rather than the PyTorch MLP. On the held-out test set, XGBoost achieves a clearly stronger overall ranking with higher PR-AUC (0.3534 vs 0.3225), while matching recall (0.5669 vs 0.5669) and landing within 1% of the MLP's operating cost (INR 5461.96 vs INR 5405.52 per 1,000 orders; precision 0.2139 vs 0.2187). Beyond tabular ranking strength, XGBoost delivers exact TreeSHAP explanations in milliseconds for operations audits, ships as a single 33 KB scikit-learn pipeline without requiring PyTorch inference runtimes or separate feature preprocessors, and avoids sensitivity to batch normalisation or random-seed variance. Keep the MLP as a documented offline benchmark.
