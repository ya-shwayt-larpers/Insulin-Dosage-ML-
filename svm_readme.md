# Insulin Dosage Level Classification — Support Vector Machine (SVM)

This directory contains the complete **Support Vector Machine (SVM)** modeling pipeline—including data verification, visual exploration, baseline modeling, hyperparameter tuning, held-out test evaluation, learning curve diagnostics, error analysis, and exported artifacts—for predicting insulin bolus dosage levels (`Low`, `Medium`, `High`).

---

## 📁 Files Included
- **`SVM_Insulin.ipynb`** — Full end-to-end Jupyter Notebook with step-by-step explanations and visualizations.
- **`saved_models/`**
  - `svm_baseline_rbf.joblib` — Baseline RBF SVM (highest Test Macro-F1).
  - `svm_tuned_linear.joblib` — Tuned Linear SVM (highest 5-Fold CV Macro-F1 & Test ROC-AUC).
- **`results/`**
  - `test_results.csv` — Summary metrics across 5-Fold CV, Validation, and Test sets.
  - `test_predictions.csv` — Row-level test predictions and class probabilities.
  - `patient_results.csv` — Per-patient evaluation metrics on the 5 unseen test patients.
- **`requirements.txt`** — Exact Python package versions used in this experiment.

---

## 🧪 Methodology & Pipeline
1. **Zero-Leakage Data Loading & Preprocessing:**
   - Used the team's shared `standard_models/load_and_split.py` on `standard_models/new data.csv` (`9,638` rows, `23` features, `23` patients).
   - **Patient-wise split** (`StratifiedGroupKFold`, `seed=42`): **Train** (16 patients, 6,553 rows), **Val** (2 patients, 1,159 rows), **Test** (5 unseen patients, 1,926 rows) with zero patient overlap.
   - Median imputation and `StandardScaler` were fitted **strictly on `X_train`** (verified visually before vs. after preprocessing).
2. **Visual Exploration & Kernel Intuition:**
   - Projected `X_train` to 2D via PCA to inspect class overlap (`Low`, `Medium`, `High`).
   - Compared `Linear`, `RBF`, and `Polynomial` SVM decision boundaries side by side.
3. **Baseline Model:**
   - Trained `SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)` on all 23 features and evaluated with `metrics.py` (`5-Fold Patient-Wise CV` + `Val`).
4. **Hyperparameter Tuning:**
   - Ran `GridSearchCV` (54 candidates × 5 patient-wise folds = 270 fits) optimizing **`f1_macro`** across `kernel` (`rbf`, `linear`, `poly`), `C`, `gamma`, and `class_weight` (`None`, `"balanced"`).
   - Best CV configuration: `kernel="linear"`, `C=0.1`, `class_weight="balanced"`.
5. **Final Evaluation & Error Analysis:**
   - Evaluated both Baseline and Tuned models once on the held-out **Test Set** (Confusion Matrix, One-vs-Rest ROC curves, per-class recall, and per-patient breakdown).
   - Plotted **Learning Curve** (Train vs. Patient-CV Macro-F1), **Top Misclassification Pairs**, and **Top 10 Feature Weights (`|coef_|`)**.

---

## 📊 Results Summary

| Model | Split | Accuracy | Macro-F1 | ROC-AUC (OvR) | Recall (Low / Medium / High) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SVM Baseline** (`RBF`, `C=1.0`, default) | 5-Fold Patient CV | 0.8506 | 0.7370 ± 0.1082 | 0.9431 | — |
| **SVM Tuned** (`Linear`, `C=0.1`, `balanced`) | 5-Fold Patient CV | **0.8756** | **0.8025 ± 0.0740** | 0.9423 | — |
| **SVM Baseline** (`RBF`, `C=1.0`, default) | Held-Out Test (5 pts) | **0.6901** | **0.6728** | 0.8335 | 0.688 / 0.452 / 0.907 |
| **SVM Tuned** (`Linear`, `C=0.1`, `balanced`) | Held-Out Test (5 pts) | 0.6274 | 0.6017 | **0.8492** | 0.516 / 0.393 / **0.947** |

---

## 🔍 Key Takeaways
- **Tuning & Regularization:** Strong regularization (`Linear SVC`, `C=0.1`, `class_weight="balanced"`) boosted 5-Fold Patient-Wise CV Macro-F1 from **0.7370 → 0.8025** (+6.5%) while reducing cross-patient variance (`std: 0.108 → 0.074`), and achieved the highest **Test ROC-AUC (0.8492)** and **High-dose Recall (94.7%)**.
- **Test Trade-off:** On the 5 unseen test patients, `class_weight="balanced"` shifted predictions away from `Low`, allowing the **Baseline RBF SVM** to achieve the highest overall **Test Macro-F1 (0.6728)**.
- **Why `Medium` Is the Hardest Class:** Because `bolus_class` discretizes a continuous dosage using fixed thresholds, `Medium` sits between two boundaries with heavy feature overlap (`carbs`, `CGM`, `patient_med_bolus`) and high inter-patient variability (ranging from 1.8% to 49.7% across patients).

---

## 🚀 How to Run / Load Saved Models
```bash
pip install -r requirements.txt
```

```python
import joblib

model = joblib.load("saved_models/svm_baseline_rbf.joblib")
# or: model = joblib.load("saved_models/svm_tuned_linear.joblib")
```
