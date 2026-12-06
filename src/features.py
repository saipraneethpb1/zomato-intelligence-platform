"""Shared feature engineering and preprocessing pipelines for training and serving."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "order_hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_order_freq",
    "dist_x_rain",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]

SERVING_RAW_INPUT_COLUMNS = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]

DISTANCE_BAND_CUTS = (3.0, 6.0)


@lru_cache(maxsize=2)
def _load_restaurants(path_str: str = "data/restaurants.csv") -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists():
        path = Path(__file__).resolve().parent.parent / "data" / "restaurants.csv"
    return pd.read_csv(path)


def compute_restaurant_freq_counts(train_df: pd.DataFrame) -> dict[int, int]:
    """Compute training-set restaurant_id frequency lookup dictionary."""
    counts = train_df["restaurant_id"].value_counts()
    return {int(k): int(v) for k, v in counts.items()}


def build_features(df: pd.DataFrame, freq_counts: dict[int, int]) -> pd.DataFrame:
    """Deterministic feature builder embedded as the first step of all saved pipelines.

    Joins restaurants.csv, extracts hour + peak-hour flag + cyclical sin/cos hour,
    maps restaurant_id via training-set freq_counts, and adds interaction and binned features.
    """
    out = df.copy()

    # (a) Join restaurant metadata if not already attached
    rest_cols = ["cuisine", "rating", "avg_prep_min", "price_tier"]
    missing_rest_cols = [c for c in rest_cols if c not in out.columns]
    if missing_rest_cols:
        rest = _load_restaurants()[["restaurant_id"] + missing_rest_cols]
        out = out.merge(rest, on="restaurant_id", how="left")

    # (b) Parse order_ts and extract hour + peak-hour indicator (19 to 21 inclusive)
    ts = pd.to_datetime(out["order_ts"])
    hour = ts.dt.hour.astype(float)
    out["order_hour"] = hour
    out["is_peak_hour"] = ((hour >= 19) & (hour <= 21)).astype(float)

    # (c) Cyclical hour encoding
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    # (d) Training-set frequency encoding of restaurant_id (unseen -> 0)
    out["restaurant_order_freq"] = (
        out["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    )

    # (e) Interaction feature: distance_km * rain/heavy_rain indicator (preserves NaN for CV imputation)
    weather_series = out["weather"]
    rain_indicator = np.where(
        weather_series.isna(),
        np.nan,
        weather_series.isin(["rain", "heavy_rain"]).astype(float),
    )
    out["dist_x_rain"] = out["distance_km"].astype(float) * rain_indicator

    # (e) Binned feature: distance_band with domain cut points (<=3, 3-6, >6 km)
    dist_vals = out["distance_km"].astype(float)
    band = np.where(
        dist_vals.isna(),
        None,
        np.where(
            dist_vals <= DISTANCE_BAND_CUTS[0],
            "short",
            np.where(dist_vals <= DISTANCE_BAND_CUTS[1], "medium", "long"),
        ),
    )
    out["distance_band"] = pd.Series(band, index=out.index, dtype=object)

    return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def make_feature_transformer(freq_counts: dict[int, int]) -> FunctionTransformer:
    """Wrap build_features with training-set freq_counts so it serializes inside pipelines."""
    return FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False,
    )


def make_preprocessor(drop_first: bool = False, scale_numeric: bool = True) -> ColumnTransformer:
    """Build ColumnTransformer for numeric imputation/scaling and categorical OHE."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    ohe_kwargs: dict[str, Any] = {
        "handle_unknown": "ignore",
        "sparse_output": False,
    }
    if drop_first:
        ohe_kwargs["drop"] = "first"

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(**ohe_kwargs)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_model_pipeline(
    estimator: Any,
    freq_counts: dict[int, int],
    drop_first: bool = False,
    scale_numeric: bool = True,
) -> Pipeline:
    """Construct end-to-end scikit-learn Pipeline starting with build_features."""
    return Pipeline(
        [
            ("features", make_feature_transformer(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=drop_first, scale_numeric=scale_numeric)),
            ("model", estimator),
        ]
    )
