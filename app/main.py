"""FastAPI serving application for ETA, Cancellation Risk, and Support Assistant."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from app.assistant import SupportAssistant
from mlops.monitoring import MetricsTracker
from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SERVING_RAW_INPUT_COLUMNS,
)

ETA_MODEL_VERSION = "eta-lasso-v1.0"
CANCEL_MODEL_VERSION = "cancel-xgb-v1.0"
ASSISTANT_VERSION = "support-rag-v1.0"


class OrderRequest(BaseModel):
    """Validated order payload for both ETA and cancellation-risk predictions."""

    restaurant_id: int = Field(..., ge=1, description="Restaurant identifier (>= 1)")
    order_ts: str = Field(..., description="Order timestamp in ISO format, e.g. 2026-03-15 20:15")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1, description="Item count in basket (>= 1)")
    order_value_inr: float = Field(..., gt=0, description="Order value in INR (> 0)")
    distance_km: float = Field(..., gt=0, description="Restaurant-to-customer distance in km (> 0)")
    prep_time_min: float = Field(..., gt=0, description="Live kitchen prep-time estimate in minutes (> 0)")
    rider_load: int = Field(..., ge=0, description="Active orders currently assigned to nearby rider pool (>= 0)")
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]

    @field_validator("order_ts")
    @classmethod
    def _validate_order_ts(cls, v: str) -> str:
        try:
            pd.to_datetime(v)
        except Exception as exc:
            raise ValueError(f"Invalid order_ts timestamp: {v!r}") from exc
        return v


class AskRequest(BaseModel):
    """Validated customer question payload for the support assistant."""

    question: str = Field(..., min_length=1, max_length=2000)


class AppState:
    eta_pipeline: Any = None
    cancel_pipeline: Any = None
    cancel_threshold: float = 0.60
    cancel_model_name: str = CANCEL_MODEL_VERSION
    assistant: SupportAssistant | None = None
    tracker: MetricsTracker = MetricsTracker()


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load saved pipelines, threshold, support assistant, and metrics tracker once at startup."""
    root = Path(".")
    if not (root / "models" / "eta_pipeline.joblib").exists():
        root = Path(__file__).resolve().parent.parent

    state.eta_pipeline = joblib.load(root / "models" / "eta_pipeline.joblib")
    state.cancel_pipeline = joblib.load(root / "models" / "cancel_pipeline.joblib")

    with open(root / "models" / "cancel_threshold.json", "r", encoding="utf-8") as f:
        thr_data = json.load(f)
    state.cancel_threshold = float(thr_data["threshold"])
    state.cancel_model_name = str(thr_data.get("model", CANCEL_MODEL_VERSION))

    state.assistant = SupportAssistant(
        persist_dir=str(root / "chroma_store"),
        help_center_path=str(root / "data" / "help_center.json"),
    )
    state.tracker = MetricsTracker(log_path=root / "logs" / "predictions.jsonl")
    yield


app = FastAPI(
    title="Zomato Order Intelligence Platform API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Welcome to the Zomato Order Intelligence Platform API",
        "version": "1.0.0",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, Any]:
    return {
        "models": {
            "eta": {
                "name": type(state.eta_pipeline.named_steps["model"]).__name__,
                "version": ETA_MODEL_VERSION,
                "first_pipeline_step": "build_features (FunctionTransformer)",
            },
            "cancel_risk": {
                "name": state.cancel_model_name,
                "version": CANCEL_MODEL_VERSION,
                "threshold": state.cancel_threshold,
                "first_pipeline_step": "build_features (FunctionTransformer)",
            },
            "support_assistant": {
                "version": ASSISTANT_VERSION,
                "index_available": bool(state.assistant and state.assistant.index_available),
                "rag_threshold": state.assistant.threshold if state.assistant else None,
            },
        },
        "raw_input_features": SERVING_RAW_INPUT_COLUMNS,
        "engineered_numeric_features": NUMERIC_FEATURES,
        "engineered_categorical_features": CATEGORICAL_FEATURES,
        "monitoring": state.tracker.snapshot(),
    }


@app.post("/predict/eta")
def predict_eta(req: OrderRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        row_df = pd.DataFrame([req.model_dump()])
        pred = float(state.eta_pipeline.predict(row_df)[0])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.tracker.record_prediction(
            endpoint="/predict/eta",
            model_version=ETA_MODEL_VERSION,
            prediction=round(pred, 6),
            confidence=1.0,
            latency_ms=latency_ms,
        )
        return {
            "eta_minutes": pred,
            "model_version": ETA_MODEL_VERSION,
        }
    except Exception:
        state.tracker.record_error()
        raise


@app.post("/predict/cancel-risk")
def predict_cancel_risk(req: OrderRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        row_df = pd.DataFrame([req.model_dump()])
        prob = float(state.cancel_pipeline.predict_proba(row_df)[0, 1])
        flag = int(prob >= state.cancel_threshold)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.tracker.record_prediction(
            endpoint="/predict/cancel-risk",
            model_version=CANCEL_MODEL_VERSION,
            prediction=flag,
            confidence=prob,
            latency_ms=latency_ms,
            cancel_flag=flag,
        )
        return {
            "cancel_probability": prob,
            "flag": flag,
            "threshold": state.cancel_threshold,
            "model_version": CANCEL_MODEL_VERSION,
        }
    except Exception:
        state.tracker.record_error()
        raise


@app.post("/support/ask")
def support_ask(req: AskRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        assert state.assistant is not None
        result = state.assistant.answer(req.question)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        state.tracker.record_prediction(
            endpoint="/support/ask",
            model_version=ASSISTANT_VERSION,
            prediction="refused" if result["refused"] else (result["sources"][0] if result["sources"] else "answered"),
            confidence=float(result.get("top_dense_similarity", 0.0)),
            latency_ms=latency_ms,
        )
        return {
            "answer": result["answer"],
            "refused": result["refused"],
            "sources": result["sources"],
            "guardrails": result["guardrails"],
        }
    except Exception:
        state.tracker.record_error()
        raise
