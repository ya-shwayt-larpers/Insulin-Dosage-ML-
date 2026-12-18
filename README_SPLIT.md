# Team Guide: Deterministic Zero-Leakage 70/10/20 Split (`load_and_split.py`)

Every team member can reproduce the **exact same** patient-grouped **70% Train / 10% Validation / 20% Test** split by changing only **one variable** (`DATA_PATH`).

## 5-Line Python Usage

```python
from load_and_split import load_and_split

DATA_PATH = r"D:\ML FOR ANIGRAVITY\features_final.csv"  # <-- change ONLY this path
(X_train, y_train, g_train), (X_val, y_val, g_val), (X_test, y_test, g_test) = load_and_split(DATA_PATH)
print(X_train.shape, X_val.shape, X_test.shape)
```

## CLI Usage

```bash
# Default (reads ./features_final.csv or $DATA_PATH)
python load_and_split.py --data-path /path/to/features_final.csv

# Export train.parquet / val.parquet / test.parquet into local splits/ (git-ignored)
python load_and_split.py --data-path /path/to/features_final.csv --save-splits
```

## Built-In Zero-Leakage Guarantees
- **Patient-level grouping (`id`):** Zero patient overlap across Train, Validation, and Test (`seed=42`).
- **Locked holdout protection:** Automatically reads `final_features.json` (and the `split` column if present) to keep all locked holdout patients (`[5, 16, 18, 20]`) strictly inside `Test`, failing loudly if anyone tries to re-open them for training or tuning (`respect_locked_holdout=False`).
- **Column & numerical hygiene:** Asserts zero forbidden columns (`insulin`, `basal`, `bolus`, `is_test`, IDs, demographics, raw timestamps, target) and zero `inf` / `-inf` values in `X`.
- **Fold-local rule:** Always fit imputers, scalers, encoders, and models strictly on `(X_train, y_train)`, tune hyperparameters on `(X_val, y_val)`, and evaluate once on `(X_test, y_test)`.
