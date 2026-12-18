"""Data drift detection: two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI).

Run from repository root:
    PYTHONPATH=. python mlops/drift.py
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

MONITORED_NUMERIC_FEATURES = [
    ("items", True),
    ("order_value_inr", True),
    ("distance_km", True),
    ("prep_time_min", True),
    ("rider_load", True),
    ("promo_used", True),
]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def classify_psi(psi: float) -> str:
    if psi < 0.1:
        return "no drift"
    if psi <= 0.2:
        return "monitor"
    return "significant drift"


def compute_numeric_psi(
    ref_vals: np.ndarray, cur_vals: np.ndarray, n_quantiles: int = 10
) -> tuple[float, int]:
    """Compute PSI using reference quantile edges (duplicate edges dropped); empty bins get +1e-4."""
    ref = ref_vals[~np.isnan(ref_vals)]
    cur = cur_vals[~np.isnan(cur_vals)]

    quantiles = np.linspace(0.0, 1.0, n_quantiles + 1)
    raw_edges = np.quantile(ref, quantiles)
    edges = np.unique(raw_edges)

    if len(edges) <= 2:
        # Feature collapses to a single bin (e.g., binary promo_used whose quantiles are all 0 or 1)
        if len(edges) < 2:
            return 0.0, 1
        # Check whether internal quantile cuts collapsed so only [min, max] remains
        return 0.0, 1

    # Extend outer edges slightly to capture any shifted values outside reference range
    edges_ext = edges.copy()
    edges_ext[0] = -np.inf
    edges_ext[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges_ext)
    cur_counts, _ = np.histogram(cur, bins=edges_ext)
    n_bins = int(len(ref_counts))

    exp_shares = ref_counts.astype(float) / max(len(ref), 1)
    act_shares = cur_counts.astype(float) / max(len(cur), 1)

    exp_adj = np.where(exp_shares == 0.0, EPS, exp_shares)
    act_adj = np.where(act_shares == 0.0, EPS, act_shares)

    psi = float(np.sum((act_adj - exp_adj) * np.log(act_adj / exp_adj)))
    return psi, n_bins


def compute_weather_psi(ref_weather: pd.Series, cur_weather: pd.Series) -> tuple[float, int]:
    """Compute categorical PSI over clear, rain, heavy_rain, and missing."""
    r = ref_weather.fillna("missing").astype(str)
    c = cur_weather.fillna("missing").astype(str)

    exp_shares = np.array([(r == cat).mean() for cat in WEATHER_CATEGORIES], dtype=float)
    act_shares = np.array([(c == cat).mean() for cat in WEATHER_CATEGORIES], dtype=float)

    exp_adj = np.where(exp_shares == 0.0, EPS, exp_shares)
    act_adj = np.where(act_shares == 0.0, EPS, act_shares)
    psi = float(np.sum((act_adj - exp_adj) * np.log(act_adj / exp_adj)))
    return psi, len(WEATHER_CATEGORIES)


def make_shifted_test(test_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Shift test_df: +4 km to distance_km, and relabel other weather (incl. missing) to heavy_rain until 25%."""
    shifted = test_df.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4.0

    target_heavy = int(round(0.25 * len(shifted)))
    is_heavy = shifted["weather"].fillna("missing") == "heavy_rain"
    current_heavy = int(is_heavy.sum())
    needed = max(0, target_heavy - current_heavy)

    other_idx = shifted.index[~is_heavy].to_numpy()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(other_idx, size=needed, replace=False)
    shifted.loc[chosen, "weather"] = "heavy_rain"
    assert int((shifted["weather"] == "heavy_rain").sum()) == target_heavy
    return shifted


def evaluate_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Run KS + PSI on all 6 numeric inputs and 4-category PSI on weather."""
    rows: list[dict[str, Any]] = []
    for col, is_model_feat in MONITORED_NUMERIC_FEATURES:
        ref_v = ref_df[col].to_numpy(dtype=float)
        cur_v = cur_df[col].to_numpy(dtype=float)
        ref_clean = ref_v[~np.isnan(ref_v)]
        cur_clean = cur_v[~np.isnan(cur_v)]
        ks_stat, ks_p = ks_2samp(ref_clean, cur_clean)
        psi, n_bins = compute_numeric_psi(ref_v, cur_v, n_quantiles=10)
        rows.append(
            {
                "feature": col,
                "model_feature": "Yes" if is_model_feat else "not a model feature",
                "bins_used": n_bins,
                "ks_stat": float(ks_stat),
                "ks_p": float(ks_p),
                "psi": psi,
                "status": classify_psi(psi),
            }
        )

    w_psi, w_bins = compute_weather_psi(ref_df["weather"], cur_df["weather"])
    rows.append(
        {
            "feature": "weather (4 categories)",
            "model_feature": "Yes",
            "bins_used": w_bins,
            "ks_stat": None,
            "ks_p": None,
            "psi": w_psi,
            "status": classify_psi(w_psi),
        }
    )
    return rows


def main() -> None:
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    shifted_df = make_shifted_test(test_df, seed=42)

    unshifted = evaluate_drift(train_df, test_df)
    shifted = evaluate_drift(train_df, shifted_df)

    # Assert Part E acceptance criteria
    for row in unshifted:
        assert row["psi"] <= 0.2, f"Unexpected significant drift on unshifted test: {row}"
    dist_shifted = next(r for r in shifted if r["feature"] == "distance_km")
    assert dist_shifted["psi"] > 0.2, f"Expected significant drift on shifted distance_km: {dist_shifted}"

    print("Drift check (train vs unshifted test):")
    for r in unshifted:
        ks_txt = "N/A" if r["ks_stat"] is None else f"{r['ks_stat']:.4f} (p={r['ks_p']:.3g})"
        print(f"  {r['feature']:24s} | bins={r['bins_used']:2d} | KS={ks_txt:22s} | PSI={r['psi']:.4f} | {r['status']}")

    print("\nDrift check (train vs shifted test: +4 km distance, 25% heavy_rain):")
    for r in shifted:
        ks_txt = "N/A" if r["ks_stat"] is None else f"{r['ks_stat']:.4f} (p={r['ks_p']:.3g})"
        print(f"  {r['feature']:24s} | bins={r['bins_used']:2d} | KS={ks_txt:22s} | PSI={r['psi']:.4f} | {r['status']}")


if __name__ == "__main__":
    main()
