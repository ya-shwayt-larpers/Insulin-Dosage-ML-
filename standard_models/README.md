# Standard Models Guide (`standard_models/`)

Use **this folder** for all **non-tree models**: `LogisticRegression`, `SVM`, `KNN`, `MLP` / Neural Networks.

## Files in This Folder
- `new data.csv` — cleaned, zero-leakage bolus dataset (`9,638` events, `23` causal features, target `bolus_class`: `Low` / `Medium` / `High`).
- `load_and_split.py` — produces the **exact same patient-grouped 70/10/20 split** as `tree_models/`, and automatically fits `SimpleImputer(strategy="median")` + `StandardScaler()` **strictly on `X_train` only** (`0 NaNs`, zero leakage).

## Setup
```bash
pip install pandas numpy scikit-learn
```

## How to Use (Copy & Paste)
Put your notebook or `.py` file **inside `standard_models/`** (or pass the full path to `new data.csv`):

```python
from load_and_split import load_and_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

# 1. Load Train & Val (already median-imputed and standard-scaled using X_train only!)
(X_train, y_train, _), (X_val, y_val, _), _ = load_and_split("new data.csv")

# 2. Train directly on X_train (no extra imputation or scaling needed)
clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
clf.fit(X_train, y_train)

# 3. Evaluate on X_val
y_pred = clf.predict(X_val)
print("Val Accuracy:", round(accuracy_score(y_val, y_pred), 4))
print("Val Macro-F1:", round(f1_score(y_val, y_pred, average="macro"), 4))
```

## If Your File Is in Another Folder
Pass your local path directly (or edit `DATA_PATH` at the top of `load_and_split.py`):
```python
(X_train, y_train, _), (X_val, y_val, _), _ = load_and_split(r"D:\path\to\standard_models\new data.csv")
```

## Important Rules (Zero Leakage)
- **No extra preprocessing needed:** `X_train`, `X_val`, and `X_test` are already imputed & scaled strictly from `X_train` statistics (`0 NaNs`). Do **not** re-fit a scaler on combined data.
- **Same split across the whole team:** `Train` = 16 patients (`6,553` rows), `Val` = 2 patients (`1,159` rows), `Test` = 5 patients (`1,926` rows, including locked holdout `[5, 16, 18, 20]`).
- **Do NOT touch `X_test` while tuning.** Compare models using `Validation Accuracy` and `Validation Macro-F1` on `X_val` only, and evaluate on `X_test` **once** at the very end.
