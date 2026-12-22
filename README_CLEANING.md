# Data Cleaning & Feature Engineering README (`data_cleaning_simple.ipynb` → `new data.csv`)

This document explains the simple, zero-leakage cleaning and feature engineering pipeline in [`data_cleaning_simple.ipynb`](data_cleaning_simple.ipynb) that turns raw `AZT1D.csv` into **`new data.csv`** — ready to pass directly into `load_and_split("new data.csv")` for model training.

## Input & Output
- **Input:** `AZT1D.csv` — `279,550` rows × `37` columns (23 patients, 5-minute intervals).
- **Output:** `new data.csv` — `9,638` bolus events (`bolus > 0`) × `27` columns (`id`, `date`, `split`, `bolus_class` + **23 strictly causal features**).

## Step-by-Step Pipeline

1. **Load & Sort:** Parsed `date` and sorted chronologically per patient (`id`, `date`).
2. **Column Pruning:** Dropped 100%-empty columns, demographics, constant device metadata, and forbidden leakage columns (`insulin`, `basal`).
3. **Causal Cleaning:**
   - Filled missing `carbs` and `bolus` with `0.0`.
   - Saved `cgm_missing_flag` before filling, then applied bounded `groupby("id")["CGM"].ffill(limit=6)` (max **30 minutes**). Never used `bfill()` or `interpolate()`.
4. **Past-Only Feature Engineering (23 features, all computed strictly inside `groupby("id")`):**
   - **Current pre-bolus inputs:** `CGM`, `cgm_missing_flag`, `carbs`, `has_carbs`, `cgm_above_target`
   - **CGM trends:** `cgm_delta_15m`, `cgm_delta_30m`, `cgm_delta_60m`, `cgm_mean_1h`, `cgm_std_1h` (rolling windows on `shift(1)`)
   - **Past bolus & carb history (IOB proxy):** `bolus_sum_3h`, `bolus_sum_24h`, `carbs_sum_3h`, `prev_bolus` (all on `shift(1)`)
   - **Shifted patient history:** `carb_ratio`, `est_meal_bolus`, `patient_med_bolus`, `tod_med_bolus` (all expanding prior stats with `shift(1)`)
   - **Cyclical time & lagged context:** `hour_sin`, `hour_cos`, `is_weekend`, `sleep_prev`, `exercise_prev` (`shift(1)`)
5. **Target, Holdout Lock & Export:**
   - Isolated all patients with any `is_test == True` row (`[5, 16, 18, 20]`) entirely into `split = "holdout"`.
   - Filtered to bolus events (`bolus > 0`), created `bolus_class` (`Low <= 2U`, `Medium (2, 5]U`, `High > 5U`), dropped raw `bolus`, `is_test`, and `misc_notes`, asserted zero `inf`, and saved `new data.csv`.

## Ready-to-Train Usage

```python
from load_and_split import load_and_split

(X_train, y_train, g_train), (X_val, y_val, g_val), (X_test, y_test, g_test) = load_and_split("new data.csv")
```
