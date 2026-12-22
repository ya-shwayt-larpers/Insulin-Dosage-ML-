# Tree Models Guide (`tree_models/`)

Use **this folder** for all **tree-based models**: `DecisionTree`, `RandomForest`, `HistGradientBoosting`, `XGBoost`, `LightGBM`.

## Files in This Folder
- `new data.csv` — cleaned, zero-leakage bolus dataset (`9,638` events, `23` causal features, target `bolus_class`: `Low` / `Medium` / `High`).
- `load_and_split.py` — deterministic, patient-grouped **70% Train / 10% Val / 20% Test** splitter (keeps features unscaled and `NaN`s intact, since tree models handle them natively).
- `decision_tree_baseline.ipynb` & `random_forest_baseline.ipynb` — ready-to-run baseline notebooks.

## Setup
```bash
pip install pandas numpy scikit-learn matplotlib
```

## How to Use (Copy & Paste)
Put your notebook or `.py` file **inside `tree_models/`** (or pass the full path to `new data.csv`):

```python
from load_and_split import load_and_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# 1. Load Train & Val (leave X_test untouched while tuning!)
(X_train, y_train, _), (X_val, y_val, _), _ = load_and_split("new data.csv")

# 2. Train on X_train
clf = RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced_subsample", random_state=42)
clf.fit(X_train, y_train)

# 3. Evaluate on X_val
y_pred = clf.predict(X_val)
print("Val Accuracy:", round(accuracy_score(y_val, y_pred), 4))
print("Val Macro-F1:", round(f1_score(y_val, y_pred, average="macro"), 4))
```

## If Your File Is in Another Folder
Pass your local path directly (or edit `DATA_PATH` at the top of `load_and_split.py`):
```python
(X_train, y_train, _), (X_val, y_val, _), _ = load_and_split(r"D:\path\to\tree_models\new data.csv")
```

## Important Rules (Zero Leakage)
- **Same split across the whole team:** `Train` = 16 patients (`6,553` rows), `Val` = 2 patients (`1,159` rows), `Test` = 5 patients (`1,926` rows, including locked holdout `[5, 16, 18, 20]`).
- **Do NOT touch `X_test` while tuning.** Compare models using `Validation Accuracy` and `Validation Macro-F1` on `X_val` only.
- **Final evaluation only:** Once the team picks the best model, evaluate it **once** on `X_test`.
