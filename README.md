# Logistic Regression: Hyperparameter Tuning

## Task
Multiclass classification of `bolus_class` (Low, Medium, High) using multinomial logistic regression, evaluated on patients not seen during training.

## Evaluation Setup
- **Split:** patient-grouped, using `load_and_split.py` (16 training, 2 validation and 5 test patients).
- **Primary metric:** macro F1, because the classes are imbalanced.
- **Model selection:** 5-fold `StratifiedGroupKFold` on the training set, so that no patient appears in both the fitting and evaluation folds.

## Hyperparameters

| Hyperparameter | Meaning |
|---|---|
| `C` | Inverse of regularization strength. Smaller values give stronger regularization and a simpler model. |
| `class_weight` | Penalty applied to errors in each class during training. Higher weights give minority classes more influence. |

## Tuning Process

### Round 1: Initial grid search
- `C`: 0.001, 0.01, 0.1, 1, 10, 100
- `class_weight`: `None`, `balanced`
- Imputation and scaling were fitted once on the whole training set.
- **Best:** `C=1`, `class_weight="balanced"` (CV macro F1 = 0.757).

### Exploratory trials (not included in the final notebook)
L1 and elastic-net penalties and several custom class weights were tried. The CV differences were small compared with the variation between folds. Custom class weights showed the most promise on the validation set.

### Round 2: Extended search (final)
- `C`: 0.1, 1, 10
- `class_weight`: `None`, `balanced`, and nine custom settings with Low = 1, Medium in {1.3, 1.6, 2.0} and High in {1.5, 2.0, 2.5}
- Imputation and scaling were moved into a `Pipeline`, so they are fitted within each fold.
- Four feature configurations were compared:

| Features | CV macro F1 | Validation macro F1 |
|---|---|---|
| **Original** | **0.768** | 0.696 |
| Log transform | 0.754 | 0.652 |
| Interaction terms | 0.762 | 0.736 |
| Log + interactions | 0.751 | 0.722 |

The configuration was selected by cross-validation only.

## Final Model
- **Features:** original
- **`C`:** 0.1
- **`class_weight`:** `{Low: 1, Medium: 2.0, High: 2.5}`

## Results

| Metric | Round 1 model | Final model |
|---|---|---|
| CV macro F1 | 0.757 | 0.768 |
| Validation macro F1 | 0.702 | 0.696 |
| Test accuracy | 0.773 | 0.777 |
| Test macro F1 | 0.756 | 0.757 |
| Test ROC AUC (one-vs-rest) | 0.897 | 0.895 |

The majority-class baseline achieves a test macro F1 of 0.233.

## Conclusion and Limitations
- Tuning did not produce a meaningful improvement: test performance is essentially unchanged.
- The CV scores of the two rounds are not strictly comparable, because preprocessing was fitted differently.
- The selected values lie at the edge of the grid (smallest `C`, largest weights), so a wider search is possible.
- The validation set contains only two patients, so its scores are uncertain.
- The test set was evaluated in both rounds, so the final test figures may be slightly optimistic.
