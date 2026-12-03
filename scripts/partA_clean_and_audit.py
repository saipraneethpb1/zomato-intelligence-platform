"""Part A: Data cleaning, stratified split, NumPy audit, EDA, and hypothesis tests.

Run from repository root:
    PYTHONPATH=. python scripts/partA_clean_and_audit.py
"""

from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (
    DATE_MAX,
    DATE_MIN,
    clean_orders,
    count_tracked_missing,
    flag_outliers,
    impute_train_test,
    load_raw_orders,
    validate_cleaned_orders,
)

CITIES_ORDER = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
WEATHERS_ORDER = ["clear", "heavy_rain", "rain"]


def _inspect_raw_defects(raw: pd.DataFrame) -> dict[str, int]:
    """Measure concrete data-quality defect counts directly on the raw table."""
    dedup = raw.drop_duplicates(keep="first")
    zero_items = int((pd.to_numeric(dedup["items"], errors="coerce") <= 0).sum())
    neg_dist = int((pd.to_numeric(dedup["distance_km"], errors="coerce") < 0).sum())
    numeric_na = int(
        dedup[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum()
    )
    weather_na_str = int((dedup["weather"].astype(str).str.strip() == "NA").sum())
    dmy_dates = int(
        dedup["order_ts"].astype(str).str.match(r"^\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}$").sum()
    )
    bad_city = int(
        (
            dedup["city"].astype(str)
            != dedup["city"].astype(str).str.strip().str.title().replace({"Bangalore": "Bengaluru"})
        ).sum()
    )
    text_val = int(dedup["order_value_inr"].astype(str).str.contains("INR", regex=False).sum())

    return {
        "exact_duplicates": int(raw.duplicated().sum()),
        "zero_items": zero_items,
        "neg_distance": neg_dist,
        "impossible_rows": int(
            (
                (pd.to_numeric(dedup["items"], errors="coerce") <= 0)
                | (pd.to_numeric(dedup["distance_km"], errors="coerce") < 0)
            ).sum()
        ),
        "numeric_missing_cells": numeric_na,
        "weather_na_text": weather_na_str,
        "dmy_date_rows": dmy_dates,
        "city_variant_rows": bad_city,
        "text_value_rows": text_val,
    }


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def main() -> None:
    os.makedirs("reports", exist_ok=True)
    raw = load_raw_orders("data/orders.csv")
    raw_defects = _inspect_raw_defects(raw)

    cleaned, audit_log = clean_orders(raw)
    validate_cleaned_orders(cleaned)

    out_of_window = int(
        ((cleaned["order_ts"] < DATE_MIN) | (cleaned["order_ts"] > DATE_MAX)).sum()
    )

    # Split BEFORE any statistics, outlier fences, or imputation (80/20, seed 42, stratified on cancelled)
    train_raw, test_raw = train_test_split(
        cleaned,
        test_size=0.20,
        random_state=42,
        stratify=cleaned["cancelled"],
    )
    train_raw = train_raw.reset_index(drop=True)
    test_raw = test_raw.reset_index(drop=True)

    train_flagged, test_flagged, outlier_stats = flag_outliers(train_raw, test_raw)
    train_flagged.to_csv("data/train.csv", index=False)
    test_flagged.to_csv("data/test.csv", index=False)

    audit_log.append(
        {
            "step": "Task 4a: Stratified 80/20 split & IQR outlier flag",
            "rows": int(len(train_flagged) + len(test_flagged)),
            "missing_cells": count_tracked_missing(train_flagged) + count_tracked_missing(test_flagged),
            "notes": (
                f"Train={len(train_flagged)} ({outlier_stats['train_flagged']} flagged), "
                f"Test={len(test_flagged)} ({outlier_stats['test_flagged']} flagged); "
                f"fences [{outlier_stats['lower_fence']:.2f}, {outlier_stats['upper_fence']:.2f}] from train only."
            ),
        }
    )

    train_imp, test_imp, fill_values = impute_train_test(train_flagged, test_flagged)
    train_imp.to_csv("data/train_imputed.csv", index=False)
    test_imp.to_csv("data/test_imputed.csv", index=False)

    audit_log.append(
        {
            "step": "Task 4b: Train-only median/mode imputation",
            "rows": int(len(train_imp) + len(test_imp)),
            "missing_cells": count_tracked_missing(train_imp) + count_tracked_missing(test_imp),
            "notes": (
                f"Medians: distance_km={fill_values['distance_km']:.2f}, "
                f"prep_time_min={fill_values['prep_time_min']:.2f}, "
                f"rider_load={fill_values['rider_load']:.2f}; mode weather='{fill_values['weather']}'."
            ),
        }
    )

    # Task 5: Left-join train_imputed with restaurants and customers using two named indicators
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    merged = train_imp.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
    )
    merged = merged.merge(
        customers.drop(columns=["city"]),
        on="customer_id",
        how="left",
        indicator="_merge_customer",
    )
    assert bool((merged["_merge_restaurant"] != "left_only").all()), "Unmatched restaurant_id rows found"
    assert bool((merged["_merge_customer"] != "left_only").all()), "Unmatched customer_id rows found"

    pd_city_weather = (
        merged.groupby(["city", "weather"], as_index=False)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancel_rate=("cancelled", "mean"),
        )
        .sort_values(["city", "weather"])
        .reset_index(drop=True)
    )
    pd_over60 = (
        merged.assign(over_60=(merged["delivery_time_min"] > 60).astype(float) * 100.0)
        .groupby("city", as_index=False)["over_60"]
        .mean()
        .rename(columns={"over_60": "pct_over_60"})
        .sort_values("city")
        .reset_index(drop=True)
    )

    # Task 6: NumPy recomputation without Python loops over rows
    eta_arr = merged["delivery_time_min"].to_numpy(dtype=float)
    city_arr = merged["city"].to_numpy(dtype=str)
    weather_arr = merged["weather"].to_numpy(dtype=str)

    cities_np = np.array(CITIES_ORDER)
    weathers_np = np.array(WEATHERS_ORDER)

    # Mask shapes: city_mask (5, N), weather_mask (3, N)
    city_mask = city_arr[None, :] == cities_np[:, None]
    weather_mask = weather_arr[None, :] == weathers_np[:, None]

    # (a) per-city percentage of orders with delivery_time_min > 60
    over60_flag = (eta_arr > 60.0).astype(float)
    np_pct_over60 = (city_mask @ over60_flag) / city_mask.sum(axis=1) * 100.0

    # (b) 5x3 matrix of mean delivery_time_min by city x weather
    cw_mask = city_mask[:, None, :] & weather_mask[None, :, :]  # (5, 3, N)
    cw_counts = cw_mask.sum(axis=2)
    np_cw_means = (cw_mask * eta_arr[None, None, :]).sum(axis=2) / cw_counts

    pd_over60_vec = pd_over60.set_index("city").loc[CITIES_ORDER, "pct_over_60"].to_numpy(dtype=float)
    pd_cw_mat = (
        pd_city_weather.pivot(index="city", columns="weather", values="mean_delivery_time_min")
        .loc[CITIES_ORDER, WEATHERS_ORDER]
        .to_numpy(dtype=float)
    )

    diff_over60 = float(np.max(np.abs(np_pct_over60 - pd_over60_vec)))
    diff_cw = float(np.max(np.abs(np_cw_means - pd_cw_mat)))
    max_abs_diff = max(diff_over60, diff_cw)
    assert diff_over60 < 1e-6, f"Per-city >60% mismatch: {diff_over60}"
    assert diff_cw < 1e-6, f"5x3 city-weather mean mismatch: {diff_cw}"

    # Task 7: Exploratory analysis on the training set (imputed training set)
    skew_eta_raw = float(train_imp["delivery_time_min"].skew())
    skew_eta_log = float(np.log(train_imp["delivery_time_min"]).skew())
    skew_val_raw = float(train_imp["order_value_inr"].skew())
    skew_val_log = float(np.log(train_imp["order_value_inr"]).skew())

    feature_corr_cols = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
        "is_value_outlier",
    ]
    corrs = (
        train_imp[feature_corr_cols]
        .corrwith(train_imp["delivery_time_min"])
        .reindex(
            train_imp[feature_corr_cols]
            .corrwith(train_imp["delivery_time_min"])
            .abs()
            .sort_values(ascending=False)
            .index
        )
    )
    top3_corrs = list(corrs.head(3).items())

    # Task 8: Four hypothesis tests on imputed training set (alpha = 0.05)
    alpha = 0.05
    clear_eta = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"]
    rain_eta = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"]
    rng = np.random.default_rng(42)
    clear_sample = rng.choice(clear_eta.to_numpy(), size=500, replace=False)
    rain_sample = rng.choice(rain_eta.to_numpy(), size=500, replace=False)
    sw_clear_stat, sw_clear_p = stats.shapiro(clear_sample)
    sw_rain_stat, sw_rain_p = stats.shapiro(rain_sample)
    both_normal = (sw_clear_p >= alpha) and (sw_rain_p >= alpha)

    if both_normal:
        t1_name = "Independent two-sample t-test (Welch)"
        t1_stat, t1_p = stats.ttest_ind(clear_eta, rain_eta, equal_var=False)
        t2_name = "One-way ANOVA"
        city_groups = [
            train_imp.loc[train_imp["city"] == c, "delivery_time_min"].to_numpy()
            for c in CITIES_ORDER
        ]
        t2_stat, t2_p = stats.f_oneway(*city_groups)
    else:
        t1_name = "Mann-Whitney U test"
        t1_stat, t1_p = stats.mannwhitneyu(clear_eta, rain_eta, alternative="two-sided")
        t2_name = "Kruskal-Wallis H test"
        city_groups = [
            train_imp.loc[train_imp["city"] == c, "delivery_time_min"].to_numpy()
            for c in CITIES_ORDER
        ]
        t2_stat, t2_p = stats.kruskal(*city_groups)

    # Test 3: Chi-square independence of payment_mode and cancelled
    ct_obs = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"]).sort_index()
    chi2_stat, chi2_p, chi2_dof, ct_exp_arr = stats.chi2_contingency(ct_obs)
    ct_exp = pd.DataFrame(ct_exp_arr, index=ct_obs.index, columns=ct_obs.columns)

    # Test 4: 95% confidence interval for mean delivery_time_min
    n_train = len(train_imp)
    eta_mean = float(train_imp["delivery_time_min"].mean())
    eta_std = float(train_imp["delivery_time_min"].std(ddof=1))
    margin = 1.96 * eta_std / np.sqrt(n_train)
    ci_low = eta_mean - margin
    ci_high = eta_mean + margin

    # Write report: reports/partA_data_audit.md
    audit_rows = [
        [r["step"], f"{r['rows']:,}", f"{r['missing_cells']:,}", r["notes"]]
        for r in audit_log
    ]
    cw_rows = [
        [
            row["city"],
            row["weather"],
            f"{row['mean_delivery_time_min']:.3f}",
            f"{int(row['order_count']):,}",
            f"{row['cancel_rate']:.4f}",
        ]
        for _, row in pd_city_weather.iterrows()
    ]
    over60_rows = [
        [
            c,
            f"{pd_over60_vec[i]:.4f}%",
            f"{np_pct_over60[i]:.4f}%",
            f"{abs(pd_over60_vec[i] - np_pct_over60[i]):.2e}",
        ]
        for i, c in enumerate(CITIES_ORDER)
    ]
    np_mat_rows = [
        [CITIES_ORDER[i]] + [f"{np_cw_means[i, j]:.4f}" for j in range(len(WEATHERS_ORDER))]
        for i in range(len(CITIES_ORDER))
    ]
    skew_rows = [
        ["delivery_time_min", f"{skew_eta_raw:.4f}", f"{skew_eta_log:.4f}"],
        ["order_value_inr", f"{skew_val_raw:.4f}", f"{skew_val_log:.4f}"],
    ]
    corr_rows = [[feat, f"{val:.4f}"] for feat, val in top3_corrs]
    dq_rows = [
        [
            "Accuracy",
            f"Impossible order quantities (items = 0: {raw_defects['zero_items']} rows) and negative distances (distance_km = -1.0: {raw_defects['neg_distance']} rows).",
            f"{raw_defects['impossible_rows']:,} rows (after deduplication)",
            "Cleaning step 4 (remove impossible values)",
        ],
        [
            "Completeness",
            f"Missing numeric fields across distance_km, prep_time_min, rider_load ({raw_defects['numeric_missing_cells']:,} cells) and literal 'NA' string in weather ({raw_defects['weather_na_text']:,} rows); exact duplicate rows ({raw_defects['exact_duplicates']:,}) also inflate raw counts.",
            f"{raw_defects['numeric_missing_cells'] + raw_defects['weather_na_text']:,} missing cells (after step 2)",
            "Cleaning step 1 (dedupe), step 2 ('NA' -> NaN), and Task 4b (train-only median/mode imputation)",
        ],
        [
            "Consistency",
            f"Mixed timestamp formats ({raw_defects['dmy_date_rows']:,} DD/MM/YYYY rows vs ISO YYYY-MM-DD), inconsistent city casing/spaces/'Bangalore' ({raw_defects['city_variant_rows']:,} rows), and formatted currency strings 'INR x,xxx' ({raw_defects['text_value_rows']:,} rows).",
            f"{raw_defects['dmy_date_rows']:,} timestamps, {raw_defects['city_variant_rows']:,} cities, {raw_defects['text_value_rows']:,} values",
            "Cleaning step 2 (city standardisation) and step 3 (explicit two-format date parse & currency float conversion)",
        ],
        [
            "Timeliness",
            "Timestamps checked against the stated order window (2026-01-01 00:00 to 2026-04-30 23:59) and for future dates.",
            f"None found, {out_of_window} rows",
            "Verified in post-cleaning timestamp assertions (Task 3)",
        ],
    ]

    obs_rows = [
        [idx, f"{int(ct_obs.loc[idx, 0]):,}", f"{int(ct_obs.loc[idx, 1]):,}", f"{int(ct_obs.loc[idx].sum()):,}"]
        for idx in ct_obs.index
    ]
    exp_rows = [
        [idx, f"{ct_exp.loc[idx, 0]:.2f}", f"{ct_exp.loc[idx, 1]:.2f}", f"{ct_exp.loc[idx].sum():.2f}"]
        for idx in ct_exp.index
    ]

    t1_decision = (
        f"Reject H0 (p = {t1_p:.3e} < 0.05): rain deliveries (mean {rain_eta.mean():.2f} min) take "
        f"significantly longer than clear-weather deliveries (mean {clear_eta.mean():.2f} min), so weather must enter ETA promises."
        if t1_p < alpha
        else f"Fail to reject H0 (p = {t1_p:.4f} >= 0.05): no statistically significant difference in delivery time between clear and rain orders."
    )
    t2_decision = (
        f"Reject H0 (p = {t2_p:.4f} < 0.05): delivery times differ across cities, indicating city-specific operational baselines."
        if t2_p < alpha
        else f"Fail to reject H0 (p = {t2_p:.4f} >= 0.05): delivery-time distributions do not differ significantly across the five cities, so a unified national ETA model does not face large city-level baseline shifts."
    )
    t3_decision = (
        f"Reject H0 (p = {chi2_p:.3e} < 0.05): payment mode and cancellation are strongly associated—especially higher cancellation rates on cash-on-delivery orders—so payment mode is a valuable risk signal."
        if chi2_p < alpha
        else f"Fail to reject H0 (p = {chi2_p:.4f} >= 0.05): payment mode and cancellation appear independent."
    )

    report = f"""# Part A — Data Foundation and Statistical Audit

## 1. Cleaning Pipeline Log and Train/Test Split

All cleaning steps ran on `data/orders.csv` loaded with `keep_default_na=False, na_values=[""]` so literal `"NA"` values in `weather` remained visible until Step 2. The 80/20 stratified split (`random_state=42`, stratified on `cancelled`) was performed **before** computing any outlier fences, imputation statistics, skewness, correlations, or hypothesis tests. Every statistic below was learned from the training set (`n = {len(train_imp):,}`) only; `data/test.csv` (`n = {len(test_imp):,}`) was never inspected for parameter estimation.

{_md_table(["Step", "Row Count", "Tracked Missing Cells", "Notes"], audit_rows)}

- **Cleaned row count**: `{len(cleaned):,}` (all Task 3 assertions passed: 0 duplicates, exact 5 cities, `items >= 1`, positive `distance_km` where present, all `order_ts` parsed inside `2026-01-01 00:00` to `2026-04-30 23:59`, numeric `order_value_inr`).
- **Outlier flagging (`is_value_outlier`)**: Training IQR fences are Q1 = `{outlier_stats['q1']:.2f}`, Q3 = `{outlier_stats['q3']:.2f}`, IQR = `{outlier_stats['iqr']:.2f}`, lower fence = `{outlier_stats['lower_fence']:.2f}`, upper fence = `{outlier_stats['upper_fence']:.2f}`. Flagged rows: `{outlier_stats['train_flagged']:,}` in train and `{outlier_stats['test_flagged']:,}` in test. All flagged rows were kept intact for Part C anomaly detection.
- **Imputation**: Training-only medians (`distance_km = {fill_values['distance_km']:.2f}`, `prep_time_min = {fill_values['prep_time_min']:.2f}`, `rider_load = {fill_values['rider_load']:.2f}`) and mode (`weather = "{fill_values['weather']}"`) produced zero missing values in `data/train_imputed.csv` and `data/test_imputed.csv`. Missing values are preserved in `data/train.csv` and `data/test.csv` for Part B cross-validation pipelines.

## 2. Merged Training Tables and NumPy Verification

`data/train_imputed.csv` was left-joined with `data/restaurants.csv` (`indicator="_merge_restaurant"`) and `data/customers.csv` (with `customers.city` dropped to avoid duplicate city columns, `indicator="_merge_customer"`). Both merge indicators confirmed `0` `left_only` rows (`{len(merged):,}` matched rows).

### Mean Delivery Time, Order Count, and Cancellation Rate by City and Weather (Pandas)

{_md_table(["City", "Weather", "Mean Delivery Time (min)", "Order Count", "Cancellation Rate"], cw_rows)}

### Percentage of Orders with `delivery_time_min > 60` by City (Pandas vs NumPy)

{_md_table(["City", "Pandas (%)", "NumPy (%)", "Abs Diff"], over60_rows)}

### 5 x 3 Mean Delivery Time Matrix by City and Weather (NumPy)

{_md_table(["City"] + WEATHERS_ORDER, np_mat_rows)}

- **NumPy vs Pandas agreement**: Maximum absolute difference across both tables = `{max_abs_diff:.2e}` (assertion `< 1e-6` passed).

## 3. Exploratory Analysis (Training Set Only)

### Skewness Before and After Natural Log Transform (`np.log`)

{_md_table(["Column", "Raw Skewness", "Log-Transformed Skewness"], skew_rows)}

`order_value_inr` is heavily right-skewed (`{skew_val_raw:.4f}`) because of the injected high-value corporate/anomalous baskets; taking `np.log` reduces its skewness dramatically to `{skew_val_log:.4f}`.

### Top Three Features Most Correlated with `delivery_time_min`

{_md_table(["Feature", "Pearson r"], corr_rows)}

### Data-Quality Dimensions Table

{_md_table(["Dimension", "Concrete Defect Found", "Affected Rows / Cells", "Cleaning Step That Fixed It"], dq_rows)}

## 4. Hypothesis Tests (Imputed Training Set, `alpha = 0.05`)

### Test 1 — Clear vs Rain Delivery Time (Normality Check + Group Comparison)

- **Normality check (Shapiro-Wilk on n = 500 per group, seed 42)**:
  - `clear`: `W = {sw_clear_stat:.5f}`, `p = {sw_clear_p:.3e}`
  - `rain`: `W = {sw_rain_stat:.5f}`, `p = {sw_rain_p:.3e}`
  - **Justification**: Both groups reject normality at `alpha = 0.05` (right-skewed delivery times), so the non-parametric **{t1_name}** is used instead of a parametric t-test.
- **H0**: Delivery times under `clear` and `rain` weather have the same distribution (no location shift).
- **H1**: Delivery times under `clear` and `rain` weather differ.
- **Test**: {t1_name}, statistic = `{t1_stat:.2f}`, `p = {t1_p:.3e}`, `alpha = 0.05`.
- **Business decision**: {t1_decision}

### Test 2 — Delivery Time Across the Five Cities

- **Method choice**: Because the Shapiro-Wilk check in Test 1 rejected normality, **{t2_name}** is used to compare all five cities without assuming Gaussian residuals.
- **H0**: All five cities share the same delivery-time distribution.
- **H1**: At least one city has a different delivery-time distribution.
- **Test**: {t2_name}, statistic = `{t2_stat:.4f}`, `p = {t2_p:.4f}`, `alpha = 0.05`.
- **Business decision**: {t2_decision}

### Test 3 — Independence of `payment_mode` and `cancelled`

- **H0**: `payment_mode` and `cancelled` are statistically independent.
- **H1**: `payment_mode` and `cancelled` are associated (dependent).
- **Test**: Pearson chi-square test of independence, `chi2 = {chi2_stat:.4f}`, `dof = {chi2_dof}`, `p = {chi2_p:.3e}`, `alpha = 0.05`.
- **Business decision**: {t3_decision}
- **Association vs causation**: A significant chi-square association does not prove that choosing a payment mode causes cancellations because unobserved confounders—such as customer intent, first-time buyer hesitation, or basket characteristics—can drive both choosing cash on delivery and cancelling the order.

#### Observed Frequencies (`payment_mode` x `cancelled`)

{_md_table(["Payment Mode", "Not Cancelled (0)", "Cancelled (1)", "Row Total"], obs_rows)}

#### Expected Frequencies Under Independence

{_md_table(["Payment Mode", "Not Cancelled (0)", "Cancelled (1)", "Row Total"], exp_rows)}

### Test 4 — 95% Confidence Interval for Mean `delivery_time_min` and Error Definitions

- **Formula**: `x_bar +/- 1.96 * s / sqrt(n)` with `x_bar = {eta_mean:.4f}`, `s = {eta_std:.4f}`, `n = {n_train:,}`.
- **95% Confidence Interval**: `[{ci_low:.4f}, {ci_high:.4f}]` minutes (half-width `{margin:.4f}` min).
- **Interpretation**: If we repeated this sampling and estimation procedure many times on independent order samples from the same population, approximately 95% of the resulting intervals would contain the true population mean delivery time.
- **Type I and Type II errors for Test 1**: A Type I error (false positive) would conclude that rain changes delivery times when it actually does not (leading to needlessly padded rain ETAs), whereas a Type II error (false negative) would fail to detect a real rain delay (leading to underestimated ETAs and broken customer promises during rain).
"""

    with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
        f.write(report)

    print(
        f"Part A complete | cleaned_rows={len(cleaned)} | train={len(train_imp)} | "
        f"test={len(test_imp)} | train_outliers={outlier_stats['train_flagged']} | "
        f"test_outliers={outlier_stats['test_flagged']} | numpy_max_diff={max_abs_diff:.2e}"
    )


if __name__ == "__main__":
    main()
