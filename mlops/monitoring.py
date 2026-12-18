"""Structured JSONL prediction logging and in-process monitoring metrics (counter, gauge, latency)."""

from __future__ import annotations

import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_LOG_PATH = Path("logs/predictions.jsonl")


class MetricsTracker:
    """Thread-safe tracker for prediction counters, rolling cancel-flag gauge, and latency percentiles."""

    def __init__(self, log_path: str | Path = DEFAULT_LOG_PATH, gauge_window: int = 100) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.total_predictions: int = 0
        self.total_errors: int = 0
        self._recent_cancel_flags: deque[int] = deque(maxlen=gauge_window)
        self._latencies_ms: list[float] = []

    def record_prediction(
        self,
        *,
        endpoint: str,
        model_version: str,
        prediction: Any,
        confidence: float,
        latency_ms: float,
        cancel_flag: int | None = None,
    ) -> dict[str, Any]:
        """Log one structured JSONL record (never raw request bodies or PII) and update metrics."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": round(float(confidence), 6),
            "latency_ms": round(float(latency_ms), 4),
        }
        with self._lock:
            self.total_predictions += 1
            self._latencies_ms.append(float(latency_ms))
            if cancel_flag is not None:
                self._recent_cancel_flags.append(int(cancel_flag))
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return entry

    def record_error(self) -> None:
        with self._lock:
            self.total_errors += 1

    @property
    def recent_cancel_flag_rate(self) -> float:
        with self._lock:
            if not self._recent_cancel_flags:
                return 0.0
            return float(sum(self._recent_cancel_flags) / len(self._recent_cancel_flags))

    def latency_summary(self) -> dict[str, float]:
        with self._lock:
            if not self._latencies_ms:
                return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
            arr = np.asarray(self._latencies_ms, dtype=float)
            return {
                "count": int(len(arr)),
                "mean_ms": float(np.mean(arr)),
                "p50_ms": float(np.percentile(arr, 50)),
                "p95_ms": float(np.percentile(arr, 95)),
                "p99_ms": float(np.percentile(arr, 99)),
            }

    def snapshot(self) -> dict[str, Any]:
        return {
            "counters": {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
            },
            "gauge": {
                "recent_cancel_flag_rate_last_100": round(self.recent_cancel_flag_rate, 6),
                "cancel_window_count": len(self._recent_cancel_flags),
            },
            "latency": self.latency_summary(),
        }
