"""Canonical Phase 2B Model Routes & Native Runtime Mapping."""
import os
from pathlib import Path

RUN_DIR = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = RUN_DIR.parent
PRIVATE_BUNDLE_DIR = PACKAGE_ROOT / "private_models"
PRIVATE_MANIFEST_PATH = PRIVATE_BUNDLE_DIR / "private_manifest.json"

_env_sk161 = os.environ.get("ISLET_SK161_PYTHON", "").strip()
_env_sk190 = os.environ.get("ISLET_SK190_PYTHON", "").strip()

VENV_SK161_PY = Path(_env_sk161) if _env_sk161 else (PACKAGE_ROOT / "runtime" / ".venv_sk161" / "Scripts" / "python.exe")
VENV_SK190_PY = Path(_env_sk190) if _env_sk190 else (PACKAGE_ROOT / "runtime" / ".venv_sk190" / "Scripts" / "python.exe")

DISPLAY_CLASSES = ["Low", "Medium", "High"]

FEATURE_NAMES = [
    "CGM", "carbs", "cgm_missing_flag", "cgm_above_target",
    "cgm_delta_15m", "cgm_delta_30m", "cgm_delta_60m",
    "cgm_mean_1h", "cgm_std_1h", "has_carbs",
    "bolus_sum_3h", "bolus_sum_24h", "carbs_sum_3h",
    "prev_bolus", "carb_ratio", "est_meal_bolus",
    "patient_med_bolus", "tod_med_bolus",
    "hour_sin", "hour_cos", "is_weekend", "sleep_prev", "exercise_prev",
]

MODEL_ROUTES = {
    "lr": {
        "model_id": "lr",
        "display_name": "Logistic Regression",
        "runtime": "sk190",
        "python_exe": str(VENV_SK190_PY),
        "expected_sklearn": "1.9.0",
        "pipeline_category": "A_complete_pipeline",
        "classifier_rel": "lr/model.joblib",
        "imputer_rel": None,
        "scaler_rel": None,
        "evaluation_name": "Logistic Regression",
    },
    "svm": {
        "model_id": "svm",
        "display_name": "Support Vector Machine (SVM RBF)",
        "runtime": "sk161",
        "python_exe": str(VENV_SK161_PY),
        "expected_sklearn": "1.6.1",
        "pipeline_category": "B_standalone_with_external_preprocessing",
        "classifier_rel": "svm/model.joblib",
        "imputer_rel": "svm/imputer.joblib",
        "scaler_rel": "svm/scaler.joblib",
        "evaluation_name": "SVM (RBF)",
    },
    "dt": {
        "model_id": "dt",
        "display_name": "Decision Tree",
        "runtime": "sk190",
        "python_exe": str(VENV_SK190_PY),
        "expected_sklearn": "1.9.0",
        "pipeline_category": "C_standalone_raw_native_nan",
        "classifier_rel": "dt/model.joblib",
        "imputer_rel": None,
        "scaler_rel": None,
        "evaluation_name": "Decision Tree",
    },
    "nb": {
        "model_id": "nb",
        "display_name": "Gaussian Naive Bayes",
        "runtime": "sk161",
        "python_exe": str(VENV_SK161_PY),
        "expected_sklearn": "1.6.1",
        "pipeline_category": "B_standalone_with_external_preprocessing",
        "classifier_rel": "nb/model.joblib",
        "imputer_rel": "nb/imputer.joblib",
        "scaler_rel": "nb/scaler.joblib",
        "evaluation_name": "Naive Bayes",
    },
    "knn": {
        "model_id": "knn",
        "display_name": "K-Nearest Neighbors (KNN)",
        "runtime": "sk161",
        "python_exe": str(VENV_SK161_PY),
        "expected_sklearn": "1.6.1",
        "pipeline_category": "A_complete_pipeline",
        "classifier_rel": "knn/model.joblib",
        "imputer_rel": None,
        "scaler_rel": None,
        "evaluation_name": "KNN",
    },
    "rf": {
        "model_id": "rf",
        "display_name": "Random Forest",
        "runtime": "sk161",
        "python_exe": str(VENV_SK161_PY),
        "expected_sklearn": "1.6.1",
        "pipeline_category": "A_complete_pipeline",
        "classifier_rel": "rf/model.joblib",
        "imputer_rel": None,
        "scaler_rel": None,
        "evaluation_name": "Random Forest",
    },
}

RUNTIME_MODELS = {
    "sk161": ["svm", "nb", "knn", "rf"],
    "sk190": ["lr", "dt"],
}
