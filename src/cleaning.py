"""Data cleaning, validation, outlier flagging, and leakage-free imputation for orders.csv."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

MISSING_TRACK_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
EXPECTED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
DATE_MIN = pd.Timestamp("2026-01-01 00:00")
DATE_MAX = pd.Timestamp("2026-04-30 23:59")


def count_tracked_missing(df: pd.DataFrame) -> int:
    """Count total missing cells across the four tracked columns."""
    return int(df[MISSING_TRACK_COLS].isna().sum().sum())


def load_raw_orders(path: str = "data/orders.csv") -> pd.DataFrame:
    """Load orders.csv preserving literal 'NA' in weather until step 2."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _parse_mixed_order_ts(series: pd.Series) -> pd.Series:
    """Parse YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM separately with explicit formats."""
    s = series.astype(str).str.strip()
    iso_mask = s.str.match(r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}$")
    dmy_mask = s.str.match(r"^\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}$")

    if not (iso_mask | dmy_mask).all():
        bad = s[~(iso_mask | dmy_mask)].head(5).tolist()
        raise ValueError(f"Unrecognized order_ts format examples: {bad}")

    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    parsed.loc[iso_mask] = pd.to_datetime(s.loc[iso_mask], format="%Y-%m-%d %H:%M")
    parsed.loc[dmy_mask] = pd.to_datetime(s.loc[dmy_mask], format="%d/%m/%Y %H:%M")
    return parsed


def _parse_order_value(series: pd.Series) -> pd.Series:
    """Convert order_value_inr strings like 'INR 1,240' or numeric values to float."""
    cleaned = (
        series.astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="raise").astype(float)


def clean_orders(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run the four ordered cleaning steps and return (cleaned_df, audit_steps)."""
    work = df.copy()
    audit_log: list[dict[str, Any]] = [
        {
            "step": "Raw input (orders.csv)",
            "rows": int(len(work)),
            "missing_cells": count_tracked_missing(work),
            "notes": "Loaded with keep_default_na=False, na_values=[''] so 'NA' text survives.",
        }
    ]

    # Step 1: remove exact duplicate rows, keeping the first occurrence
    work = work.drop_duplicates(keep="first").reset_index(drop=True)
    audit_log.append(
        {
            "step": "Step 1: Remove exact duplicates",
            "rows": int(len(work)),
            "missing_cells": count_tracked_missing(work),
            "notes": "Dropped exact duplicate rows keeping first occurrence.",
        }
    )

    # Step 2: standardise strings and convert literal 'NA' in weather to true missing
    work["city"] = (
        work["city"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    work["weather"] = work["weather"].astype(str).str.strip().replace({"NA": np.nan})
    work["payment_mode"] = work["payment_mode"].astype(str).str.strip().str.lower()
    audit_log.append(
        {
            "step": "Step 2: Standardise strings & weather 'NA'",
            "rows": int(len(work)),
            "missing_cells": count_tracked_missing(work),
            "notes": "Trimmed/title-cased city, mapped Bangalore->Bengaluru, converted weather 'NA' to NaN.",
        }
    )

    # Step 3: correct types (order_value_inr to float, explicit two-format order_ts parse)
    work["order_value_inr"] = _parse_order_value(work["order_value_inr"])
    work["order_ts"] = _parse_mixed_order_ts(work["order_ts"])
    for num_col in ["distance_km", "prep_time_min", "rider_load", "delivery_time_min"]:
        work[num_col] = pd.to_numeric(work[num_col], errors="coerce").astype(float)
    for int_col in ["order_id", "customer_id", "restaurant_id", "items", "promo_used", "cancelled", "refund_issued"]:
        work[int_col] = pd.to_numeric(work[int_col], errors="raise").astype(int)
    audit_log.append(
        {
            "step": "Step 3: Correct data types & parse timestamps",
            "rows": int(len(work)),
            "missing_cells": count_tracked_missing(work),
            "notes": "Parsed 'INR x,xxx' values to float and parsed YYYY-MM-DD and DD/MM/YYYY separately.",
        }
    )

    # Step 4: remove impossible values (items == 0 and negative distance_km; keep NaN distance_km)
    impossible_mask = (work["items"] <= 0) | (work["distance_km"] < 0)
    work = work.loc[~impossible_mask].reset_index(drop=True)
    audit_log.append(
        {
            "step": "Step 4: Remove impossible values",
            "rows": int(len(work)),
            "missing_cells": count_tracked_missing(work),
            "notes": "Dropped rows with items <= 0 or distance_km < 0; kept missing values and large baskets intact.",
        }
    )

    return work, audit_log


def validate_cleaned_orders(df: pd.DataFrame) -> None:
    """Loud assertions that verify every Part A cleaning invariant."""
    assert int(df.duplicated().sum()) == 0, "Duplicate rows remain after cleaning"
    assert set(df["city"].unique()) == EXPECTED_CITIES, f"Unexpected cities: {set(df['city'].unique())}"
    assert bool((df["items"] >= 1).all()), "Found rows with items < 1"
    assert bool((df["distance_km"].dropna() > 0).all()), "Found non-positive distance_km values"
    assert bool(df["order_ts"].notna().all()), "Found unparsed NaT timestamps in order_ts"
    assert bool((df["order_ts"] >= DATE_MIN).all()), f"Found order_ts before {DATE_MIN}"
    assert bool((df["order_ts"] <= DATE_MAX).all()), f"Found order_ts after {DATE_MAX}"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric"


def flag_outliers(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Flag order_value_inr IQR outliers using fences learned strictly from train."""
    train_out = train.copy()
    test_out = test.copy()

    q1 = float(train_out["order_value_inr"].quantile(0.25))
    q3 = float(train_out["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    train_out["is_value_outlier"] = (
        (train_out["order_value_inr"] < lower) | (train_out["order_value_inr"] > upper)
    ).astype(int)
    test_out["is_value_outlier"] = (
        (test_out["order_value_inr"] < lower) | (test_out["order_value_inr"] > upper)
    ).astype(int)

    stats = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower,
        "upper_fence": upper,
        "train_flagged": int(train_out["is_value_outlier"].sum()),
        "test_flagged": int(test_out["is_value_outlier"].sum()),
    }
    return train_out, test_out, stats


def impute_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Impute numeric columns with training medians and weather with training mode."""
    train_imp = train.copy()
    test_imp = test.copy()

    fill_values: dict[str, Any] = {}
    num_cols = ["distance_km", "prep_time_min", "rider_load"]
    for col in num_cols:
        median_val = float(train_imp[col].median())
        fill_values[col] = median_val
        train_imp[col] = train_imp[col].fillna(median_val)
        test_imp[col] = test_imp[col].fillna(median_val)

    weather_mode = str(train_imp["weather"].mode(dropna=True).iloc[0])
    fill_values["weather"] = weather_mode
    train_imp["weather"] = train_imp["weather"].fillna(weather_mode)
    test_imp["weather"] = test_imp["weather"].fillna(weather_mode)

    assert int(train_imp.isna().sum().sum()) == 0, "Missing values remain in train_imputed"
    assert int(test_imp.isna().sum().sum()) == 0, "Missing values remain in test_imputed"
    return train_imp, test_imp, fill_values
