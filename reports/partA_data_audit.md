# Part A — Data Foundation and Statistical Audit

## 1. Cleaning Pipeline Log and Train/Test Split

All cleaning steps ran on `data/orders.csv` loaded with `keep_default_na=False, na_values=[""]` so literal `"NA"` values in `weather` remained visible until Step 2. The 80/20 stratified split (`random_state=42`, stratified on `cancelled`) was performed **before** computing any outlier fences, imputation statistics, skewness, correlations, or hypothesis tests. Every statistic below was learned from the training set (`n = 9,568`) only; `data/test.csv` (`n = 2,392`) was never inspected for parameter estimation.

| Step | Row Count | Tracked Missing Cells | Notes |
| --- | --- | --- | --- |
| Raw input (orders.csv) | 12,400 | 1,245 | Loaded with keep_default_na=False, na_values=[''] so 'NA' text survives. |
| Step 1: Remove exact duplicates | 12,000 | 1,200 | Dropped exact duplicate rows keeping first occurrence. |
| Step 2: Standardise strings & weather 'NA' | 12,000 | 1,440 | Trimmed/title-cased city, mapped Bangalore->Bengaluru, converted weather 'NA' to NaN. |
| Step 3: Correct data types & parse timestamps | 12,000 | 1,440 | Parsed 'INR x,xxx' values to float and parsed YYYY-MM-DD and DD/MM/YYYY separately. |
| Step 4: Remove impossible values | 11,960 | 1,437 | Dropped rows with items <= 0 or distance_km < 0; kept missing values and large baskets intact. |
| Task 4a: Stratified 80/20 split & IQR outlier flag | 11,960 | 1,437 | Train=9568 (124 flagged), Test=2392 (30 flagged); fences [-589.00, 2059.00] from train only. |
| Task 4b: Train-only median/mode imputation | 11,960 | 0 | Medians: distance_km=3.56, prep_time_min=18.20, rider_load=2.00; mode weather='clear'. |

- **Cleaned row count**: `11,960` (all Task 3 assertions passed: 0 duplicates, exact 5 cities, `items >= 1`, positive `distance_km` where present, all `order_ts` parsed inside `2026-01-01 00:00` to `2026-04-30 23:59`, numeric `order_value_inr`).
- **Outlier flagging (`is_value_outlier`)**: Training IQR fences are Q1 = `404.00`, Q3 = `1066.00`, IQR = `662.00`, lower fence = `-589.00`, upper fence = `2059.00`. Flagged rows: `124` in train and `30` in test. All flagged rows were kept intact for Part C anomaly detection.
- **Imputation**: Training-only medians (`distance_km = 3.56`, `prep_time_min = 18.20`, `rider_load = 2.00`) and mode (`weather = "clear"`) produced zero missing values in `data/train_imputed.csv` and `data/test_imputed.csv`. Missing values are preserved in `data/train.csv` and `data/test.csv` for Part B cross-validation pipelines.

## 2. Merged Training Tables and NumPy Verification

`data/train_imputed.csv` was left-joined with `data/restaurants.csv` (`indicator="_merge_restaurant"`) and `data/customers.csv` (with `customers.city` dropped to avoid duplicate city columns, `indicator="_merge_customer"`). Both merge indicators confirmed `0` `left_only` rows (`9,568` matched rows).

### Mean Delivery Time, Order Count, and Cancellation Rate by City and Weather (Pandas)

| City | Weather | Mean Delivery Time (min) | Order Count | Cancellation Rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.683 | 1,332 | 0.0593 |
| Bengaluru | heavy_rain | 65.616 | 140 | 0.1643 |
| Bengaluru | rain | 57.988 | 420 | 0.0524 |
| Delhi | clear | 51.388 | 1,304 | 0.0521 |
| Delhi | heavy_rain | 64.714 | 149 | 0.1342 |
| Delhi | rain | 57.213 | 409 | 0.0465 |
| Hyderabad | clear | 51.418 | 1,249 | 0.0568 |
| Hyderabad | heavy_rain | 65.839 | 119 | 0.1176 |
| Hyderabad | rain | 56.650 | 365 | 0.0630 |
| Mumbai | clear | 51.495 | 1,502 | 0.0732 |
| Mumbai | heavy_rain | 64.611 | 186 | 0.1344 |
| Mumbai | rain | 58.150 | 431 | 0.0742 |
| Pune | clear | 51.621 | 1,372 | 0.0510 |
| Pune | heavy_rain | 67.694 | 162 | 0.1605 |
| Pune | rain | 57.215 | 428 | 0.0561 |

### Percentage of Orders with `delivery_time_min > 60` by City (Pandas vs NumPy)

| City | Pandas (%) | NumPy (%) | Abs Diff |
| --- | --- | --- | --- |
| Bengaluru | 30.2854% | 30.2854% | 0.00e+00 |
| Delhi | 30.7197% | 30.7197% | 3.55e-15 |
| Hyderabad | 29.1979% | 29.1979% | 3.55e-15 |
| Mumbai | 30.1085% | 30.1085% | 0.00e+00 |
| Pune | 30.0204% | 30.0204% | 0.00e+00 |

### 5 x 3 Mean Delivery Time Matrix by City and Weather (NumPy)

| City | clear | heavy_rain | rain |
| --- | --- | --- | --- |
| Bengaluru | 51.6830 | 65.6164 | 57.9879 |
| Delhi | 51.3877 | 64.7141 | 57.2132 |
| Hyderabad | 51.4180 | 65.8387 | 56.6504 |
| Mumbai | 51.4955 | 64.6113 | 58.1499 |
| Pune | 51.6214 | 67.6938 | 57.2152 |

- **NumPy vs Pandas agreement**: Maximum absolute difference across both tables = `1.42e-14` (assertion `< 1e-6` passed).

## 3. Exploratory Analysis (Training Set Only)

### Skewness Before and After Natural Log Transform (`np.log`)

| Column | Raw Skewness | Log-Transformed Skewness |
| --- | --- | --- |
| delivery_time_min | 0.7173 | -0.0892 |
| order_value_inr | 10.5778 | 0.6672 |

`order_value_inr` is heavily right-skewed (`10.5778`) because of the injected high-value corporate/anomalous baskets; taking `np.log` reduces its skewness dramatically to `0.6672`.

### Top Three Features Most Correlated with `delivery_time_min`

| Feature | Pearson r |
| --- | --- |
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

### Data-Quality Dimensions Table

| Dimension | Concrete Defect Found | Affected Rows / Cells | Cleaning Step That Fixed It |
| --- | --- | --- | --- |
| Accuracy | Impossible order quantities (items = 0: 25 rows) and negative distances (distance_km = -1.0: 15 rows). | 40 rows (after deduplication) | Cleaning step 4 (remove impossible values) |
| Completeness | Missing numeric fields across distance_km, prep_time_min, rider_load (1,200 cells) and literal 'NA' string in weather (240 rows); exact duplicate rows (400) also inflate raw counts. | 1,440 missing cells (after step 2) | Cleaning step 1 (dedupe), step 2 ('NA' -> NaN), and Task 4b (train-only median/mode imputation) |
| Consistency | Mixed timestamp formats (2,400 DD/MM/YYYY rows vs ISO YYYY-MM-DD), inconsistent city casing/spaces/'Bangalore' (1,438 rows), and formatted currency strings 'INR x,xxx' (1,200 rows). | 2,400 timestamps, 1,438 cities, 1,200 values | Cleaning step 2 (city standardisation) and step 3 (explicit two-format date parse & currency float conversion) |
| Timeliness | Timestamps checked against the stated order window (2026-01-01 00:00 to 2026-04-30 23:59) and for future dates. | None found, 0 rows | Verified in post-cleaning timestamp assertions (Task 3) |

## 4. Hypothesis Tests (Imputed Training Set, `alpha = 0.05`)

### Test 1 — Clear vs Rain Delivery Time (Normality Check + Group Comparison)

- **Normality check (Shapiro-Wilk on n = 500 per group, seed 42)**:
  - `clear`: `W = 0.96188`, `p = 4.314e-10`
  - `rain`: `W = 0.97634`, `p = 3.071e-07`
  - **Justification**: Both groups reject normality at `alpha = 0.05` (right-skewed delivery times), so the non-parametric **Mann-Whitney U test** is used instead of a parametric t-test.
- **H0**: Delivery times under `clear` and `rain` weather have the same distribution (no location shift).
- **H1**: Delivery times under `clear` and `rain` weather differ.
- **Test**: Mann-Whitney U test, statistic = `5216525.00`, `p = 3.270e-65`, `alpha = 0.05`.
- **Business decision**: Reject H0 (p = 3.270e-65 < 0.05): rain deliveries (mean 57.47 min) take significantly longer than clear-weather deliveries (mean 51.52 min), so weather must enter ETA promises.

### Test 2 — Delivery Time Across the Five Cities

- **Method choice**: Because the Shapiro-Wilk check in Test 1 rejected normality, **Kruskal-Wallis H test** is used to compare all five cities without assuming Gaussian residuals.
- **H0**: All five cities share the same delivery-time distribution.
- **H1**: At least one city has a different delivery-time distribution.
- **Test**: Kruskal-Wallis H test, statistic = `2.9936`, `p = 0.5589`, `alpha = 0.05`.
- **Business decision**: Fail to reject H0 (p = 0.5589 >= 0.05): delivery-time distributions do not differ significantly across the five cities, so a unified national ETA model does not face large city-level baseline shifts.

### Test 3 — Independence of `payment_mode` and `cancelled`

- **H0**: `payment_mode` and `cancelled` are statistically independent.
- **H1**: `payment_mode` and `cancelled` are associated (dependent).
- **Test**: Pearson chi-square test of independence, `chi2 = 182.2249`, `dof = 3`, `p = 2.917e-39`, `alpha = 0.05`.
- **Business decision**: Reject H0 (p = 2.917e-39 < 0.05): payment mode and cancellation are strongly associated—especially higher cancellation rates on cash-on-delivery orders—so payment mode is a valuable risk signal.
- **Association vs causation**: A significant chi-square association does not prove that choosing a payment mode causes cancellations because unobserved confounders—such as customer intent, first-time buyer hesitation, or basket characteristics—can drive both choosing cash on delivery and cancelling the order.

#### Observed Frequencies (`payment_mode` x `cancelled`)

| Payment Mode | Not Cancelled (0) | Cancelled (1) | Row Total |
| --- | --- | --- | --- |
| card | 1,841 | 96 | 1,937 |
| cod | 1,574 | 247 | 1,821 |
| upi | 4,653 | 245 | 4,898 |
| wallet | 874 | 38 | 912 |

#### Expected Frequencies Under Independence

| Payment Mode | Not Cancelled (0) | Cancelled (1) | Row Total |
| --- | --- | --- | --- |
| card | 1810.27 | 126.73 | 1937.00 |
| cod | 1701.86 | 119.14 | 1821.00 |
| upi | 4577.54 | 320.46 | 4898.00 |
| wallet | 852.33 | 59.67 | 912.00 |

### Test 4 — 95% Confidence Interval for Mean `delivery_time_min` and Error Definitions

- **Formula**: `x_bar +/- 1.96 * s / sqrt(n)` with `x_bar = 53.9166`, `s = 14.5575`, `n = 9,568`.
- **95% Confidence Interval**: `[53.6249, 54.2083]` minutes (half-width `0.2917` min).
- **Interpretation**: If we repeated this sampling and estimation procedure many times on independent order samples from the same population, approximately 95% of the resulting intervals would contain the true population mean delivery time.
- **Type I and Type II errors for Test 1**: A Type I error (false positive) would conclude that rain changes delivery times when it actually does not (leading to needlessly padded rain ETAs), whereas a Type II error (false negative) would fail to detect a real rain delay (leading to underestimated ETAs and broken customer promises during rain).
