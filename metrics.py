"""Shared evaluation code for the Insulin Dosage Level Classification project."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import GroupKFold, cross_validate

CLASSES = ["Low", "Medium", "High", "Very High"]   # fixed order used in every table and plot
RANDOM_STATE = 42
N_SPLITS = 5
PRIMARY_METRIC = "f1_macro"

# cross_validate(..., scoring=SCORING)   |   GridSearchCV(..., scoring=SCORING, refit="f1_macro")
SCORING = {"accuracy": "accuracy",
           "precision_macro": "precision_macro",
           "recall_macro": "recall_macro",
           "f1_macro": "f1_macro",
           "roc_auc_ovr": "roc_auc_ovr"}          # needs predict_proba (SVC: probability=True)


def patient_cv(n_splits=N_SPLITS):
    """Patient-wise folds: pass groups=df['id'] to fit / cross_validate."""
    return GroupKFold(n_splits=n_splits)


def evaluate(model, X_test, y_test, name="model", classes=CLASSES):
    """Score a fitted model on held-out data. Returns (metrics dict, confusion matrix)."""
    y_test = pd.Series(y_test).astype(str)
    y_pred = pd.Series(model.predict(X_test)).astype(str)
    row = {"model": name,
           "accuracy": accuracy_score(y_test, y_pred),
           "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
           "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
           "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0)}
    recalls = recall_score(y_test, y_pred, labels=classes, average=None, zero_division=0)
    for c, r in zip(classes, recalls):
        row[f"recall_{c}"] = r
    try:
        proba = model.predict_proba(X_test)
        row["roc_auc_ovr"] = roc_auc_score(y_test, proba, multi_class="ovr", average="macro",
                                           labels=list(model.classes_))
    except Exception:
        row["roc_auc_ovr"] = np.nan                # model without predict_proba, or a class missing in y_test
    return row, confusion_matrix(y_test, y_pred, labels=classes)


def cv_evaluate(model, X, y, groups, name="model", n_splits=N_SPLITS):
    """Patient-wise cross-validation with all metrics. Returns one row (mean and std of macro-F1)."""
    res = cross_validate(model, X, pd.Series(y).astype(str), groups=groups, cv=patient_cv(n_splits),
                         scoring=SCORING, error_score=np.nan)
    row = {"model": name}
    for k in SCORING:
        row[k] = np.nanmean(res[f"test_{k}"])
    row["f1_macro_std"] = np.nanstd(res["test_f1_macro"])
    return row


def plot_confusion(cm, classes=CLASSES, title="Confusion matrix", normalize=True):
    """Confusion matrix; normalize=True shows the share of each true class."""
    cm = np.asarray(cm, dtype=float)
    if normalize:
        cm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False,
                                                            values_format=".2f" if normalize else ".0f")
    ax.set_title(title); plt.tight_layout()
    return fig
