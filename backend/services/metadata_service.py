"""Safe Public Metadata Service for Models & Synthetic Profiles (Phase 4).
Exposes zero private artifact paths, zero joblib internals, zero patient records.
"""
import copy, json, sys
from backend.config import EDUCATIONAL_DISCLAIMER, PHASE3_RUN_DIR

if str(PHASE3_RUN_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE3_RUN_DIR))

from input_preparation import DEFAULT_PROFILE_ID, list_profiles

_FEATURE_SCHEMA = json.loads((PHASE3_RUN_DIR / "config" / "feature_schema.json").read_text(encoding="utf-8"))
_ADVANCED_FIELDS = [
    {
        "name": f["name"],
        "label": f["label"],
        "unit": f["unit"],
        "type": "integer_binary" if f["unit"] == "flag" else "number",
        "demo_min": f["demo_min"],
        "demo_max": f["demo_max"],
        "explanation": f["explanation"],
    }
    for f in _FEATURE_SCHEMA["features"]
    if f["editable"] and not f["derived"] and f["name"] not in ("CGM", "carbs", "prev_bolus")
]

PRIMARY_MODELS_PUBLIC = [
    {
        "model_id": "lr",
        "display_name": "Logistic Regression",
        "algorithm": "Multinomial Logistic Regression",
        "description": "Linear multiclass classifier using median imputation and standard scaling.",
        "supported_classes": ["Low", "Medium", "High"],
        "input_feature_count": 23,
        "selected_feature_count": 23,
        "probability_support": True,
        "configuration_summary": "Median imputation · StandardScaler · C = 0.1 · Class weights {Low: 1, Medium: 2.0, High: 2.5}",
        "team_model_status": "submitted_team_model",
    },
    {
        "model_id": "svm",
        "display_name": "Support Vector Machine (SVM RBF)",
        "algorithm": "Support Vector Classification (RBF Kernel)",
        "description": "Nonlinear kernel SVM with median imputation, standard scaling, and Platt probability estimates.",
        "supported_classes": ["Low", "Medium", "High"],
        "input_feature_count": 23,
        "selected_feature_count": 23,
        "probability_support": True,
        "configuration_summary": "Median imputation · StandardScaler · RBF kernel · C = 1.0 · gamma = scale · probability = True",
        "team_model_status": "submitted_team_model",
    },
    {
        "model_id": "dt",
        "display_name": "Decision Tree",
        "algorithm": "CART Decision Tree Classifier",
        "description": "Pruned decision tree trained on raw features with native missing-value handling.",
        "supported_classes": ["Low", "Medium", "High"],
        "input_feature_count": 23,
        "selected_feature_count": 23,
        "probability_support": True,
        "configuration_summary": "Gini impurity · max_depth = 4 · min_samples_leaf = 50 · ccp_alpha = 0.005 · class_weight = balanced",
        "team_model_status": "submitted_team_model",
    },
    {
        "model_id": "nb",
        "display_name": "Gaussian Naive Bayes",
        "algorithm": "Gaussian Naive Bayes",
        "description": "Probabilistic Gaussian classifier with median imputation and standard scaling.",
        "supported_classes": ["Low", "Medium", "High"],
        "input_feature_count": 23,
        "selected_feature_count": 23,
        "probability_support": True,
        "configuration_summary": "Median imputation · StandardScaler · GaussianNB · var_smoothing = 1e-5",
        "team_model_status": "submitted_team_model",
    },
    {
        "model_id": "knn",
        "display_name": "K-Nearest Neighbors (KNN)",
        "algorithm": "K-Nearest Neighbors Classifier",
        "description": "Instance-based classifier using robust scaling, ANOVA selection of 10 features, and 11 Manhattan neighbors.",
        "supported_classes": ["Low", "Medium", "High"],
        "input_feature_count": 23,
        "selected_feature_count": 10,
        "probability_support": True,
        "configuration_summary": "Median imputation · VarianceThreshold · RobustScaler · SelectKBest(10) · K = 11 · Manhattan · Uniform voting",
        "team_model_status": "submitted_team_model",
    },
    {
        "model_id": "rf",
        "display_name": "Random Forest",
        "algorithm": "Random Forest Classifier",
        "description": "Ensemble of 150 entropy decision trees with embedded median imputation.",
        "supported_classes": ["Low", "Medium", "High"],
        "input_feature_count": 23,
        "selected_feature_count": 23,
        "probability_support": True,
        "configuration_summary": "Median imputation · 150 trees · Entropy · max_features = sqrt · class_weight = balanced_subsample",
        "team_model_status": "submitted_team_model",
    },
]


def get_public_models(availability_map: dict) -> dict:
    models = []
    for m in PRIMARY_MODELS_PUBLIC:
        item = copy.deepcopy(m)
        item["available"] = bool(availability_map.get(m["model_id"], False))
        models.append(item)
    return {
        "success": True,
        "primary_model_count": len(models),
        "models": models,
        "disclaimer": EDUCATIONAL_DISCLAIMER,
    }


def get_public_profiles() -> dict:
    raw_profiles = list_profiles()
    public_profiles = [
        {
            "profile_id": p["profile_id"],
            "display_name": p["display_name"],
            "description": p["description"],
            "is_synthetic": True,
            "assumptions": p["assumptions"],
            "context_values": p["context_values"],
        }
        for p in raw_profiles
    ]
    return {
        "success": True,
        "default_profile_id": DEFAULT_PROFILE_ID,
        "profile_count": len(public_profiles),
        "profiles": public_profiles,
        "advanced_settings_count": len(_ADVANCED_FIELDS),
        "advanced_settings": copy.deepcopy(_ADVANCED_FIELDS),
        "disclaimer": EDUCATIONAL_DISCLAIMER,
    }
