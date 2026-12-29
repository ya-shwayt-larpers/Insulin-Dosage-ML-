"""Strict Input, Advanced Override, and Feature Vector Validators (Phase 3)."""
import json, math, re
from .exceptions import InputPreparationError
from .profiles import CANONICAL_FEATURES, get_profile

PRIMARY_MODEL_IDS = ("lr", "svm", "dt", "nb", "knn", "rf")
BASIC_INPUT_KEYS = {"CGM", "carbs", "prev_bolus", "time_of_day"}
DERIVED_FEATURE_KEYS = {
    "cgm_missing_flag", "cgm_above_target", "has_carbs",
    "hour_sin", "hour_cos", "est_meal_bolus",
}
ALLOWED_ADVANCED_KEYS = {
    "cgm_delta_15m", "cgm_delta_30m", "cgm_delta_60m",
    "cgm_mean_1h", "cgm_std_1h",
    "bolus_sum_3h", "bolus_sum_24h", "carbs_sum_3h",
    "carb_ratio", "patient_med_bolus", "tod_med_bolus",
    "is_weekend", "sleep_prev", "exercise_prev",
}
BINARY_KEYS = {"is_weekend", "sleep_prev", "exercise_prev"}
NON_NEGATIVE_ADVANCED_KEYS = {
    "cgm_std_1h", "bolus_sum_3h", "bolus_sum_24h",
    "carbs_sum_3h", "patient_med_bolus", "tod_med_bolus",
}
ALLOWED_TOP_LEVEL_KEYS = {"model_id", "inputs", "profile_id", "advanced_overrides", "simulation_status", "request_id"}
TIME_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


def parse_strict_json(raw_text: str):
    """Parse strict JSON rejecting duplicate keys and NaN/Infinity constants."""
    def _no_dups(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise InputPreparationError("DUPLICATE_KEYS", "Request JSON contains duplicate keys.", field=k)
            obj[k] = v
        return obj

    def _no_const(val):
        raise InputPreparationError("NON_FINITE_VALUE", "Request JSON contains non-finite numeric constant.")

    try:
        return json.loads(raw_text, object_pairs_hook=_no_dups, parse_constant=_no_const)
    except InputPreparationError:
        raise
    except Exception:
        raise InputPreparationError("INVALID_JSON", "Request payload is not valid strict JSON.")


def _require_finite_number(val, field_name: str, allow_negative: bool = True, strictly_positive: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise InputPreparationError("INVALID_NUMERIC_TYPE", f"Field '{field_name}' must be a finite numeric value.", field=field_name)
    fval = float(val)
    if not math.isfinite(fval):
        raise InputPreparationError("NON_FINITE_VALUE", f"Field '{field_name}' must be finite (no NaN or Infinity).", field=field_name)
    if strictly_positive and fval <= 0.0:
        raise InputPreparationError("INVALID_VALUE_RANGE", f"Field '{field_name}' must be strictly positive.", field=field_name)
    if not allow_negative and fval < 0.0:
        raise InputPreparationError("NEGATIVE_VALUE_NOT_ALLOWED", f"Field '{field_name}' must be non-negative.", field=field_name)
    return fval


def _require_binary_flag(val, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise InputPreparationError("INVALID_BINARY_FLAG", f"Binary flag '{field_name}' must be 0 or 1.", field=field_name)
    if not math.isfinite(float(val)) or val not in (0, 1, 0.0, 1.0):
        raise InputPreparationError("INVALID_BINARY_FLAG", f"Binary flag '{field_name}' must be strictly 0 or 1.", field=field_name)
    return int(val)


def validate_time_of_day(time_str) -> tuple:
    """Validate 24-hour HH:MM string and return (hour: int, minute: int)."""
    if not isinstance(time_str, str):
        raise InputPreparationError("INVALID_TIME_FORMAT", "time_of_day must be a string in 24-hour HH:MM format.", field="time_of_day")
    m = TIME_RE.match(time_str)
    if not m:
        raise InputPreparationError("INVALID_TIME_FORMAT", "time_of_day must match 24-hour HH:MM (00:00 to 23:59).", field="time_of_day")
    return int(m.group(1)), int(m.group(2))


def validate_basic_inputs(payload: dict, require_model_id: bool = False) -> dict:
    """Validate top-level request structure, four primary inputs, and profile_id."""
    if not isinstance(payload, dict):
        raise InputPreparationError("INVALID_REQUEST", "Request payload must be a JSON object.")

    unknown_top = set(payload.keys()) - ALLOWED_TOP_LEVEL_KEYS
    if unknown_top:
        raise InputPreparationError("UNKNOWN_FIELD", f"Unexpected top-level field(s): {sorted(unknown_top)[0]}.")

    if require_model_id or ("model_id" in payload and payload["model_id"] is not None):
        mid = payload.get("model_id")
        if not isinstance(mid, str) or mid not in PRIMARY_MODEL_IDS:
            raise InputPreparationError("INVALID_MODEL_ID", "model_id must be one of lr, svm, dt, nb, knn, rf.", field="model_id")

    if "simulation_status" in payload and payload["simulation_status"] is not True:
        raise InputPreparationError("INVALID_SIMULATION_STATUS", "simulation_status must be true for synthetic demonstration inputs.", field="simulation_status")

    if "profile_id" not in payload or payload["profile_id"] is None:
        raise InputPreparationError("MISSING_PROFILE", "profile_id is required.", field="profile_id")
    profile = get_profile(payload["profile_id"])

    inputs = payload.get("inputs")
    if not isinstance(inputs, dict):
        raise InputPreparationError("MISSING_INPUTS", "inputs object containing CGM, carbs, prev_bolus, time_of_day is required.", field="inputs")

    unknown_in = set(inputs.keys()) - BASIC_INPUT_KEYS
    if unknown_in:
        raise InputPreparationError("UNKNOWN_FIELD", f"Unexpected input field: {sorted(unknown_in)[0]}.", field=sorted(unknown_in)[0])

    for req_key in ("CGM", "carbs", "prev_bolus", "time_of_day"):
        if req_key not in inputs or inputs[req_key] is None:
            raise InputPreparationError("MISSING_REQUIRED_INPUT", f"Missing required input '{req_key}'.", field=req_key)

    cgm = _require_finite_number(inputs["CGM"], "CGM", allow_negative=False, strictly_positive=True)
    carbs = _require_finite_number(inputs["carbs"], "carbs", allow_negative=False)
    prev_bolus = _require_finite_number(inputs["prev_bolus"], "prev_bolus", allow_negative=False)
    hour, minute = validate_time_of_day(inputs["time_of_day"])

    return {
        "CGM": cgm,
        "carbs": carbs,
        "prev_bolus": prev_bolus,
        "time_of_day": inputs["time_of_day"],
        "hour": hour,
        "minute": minute,
        "profile_id": profile["profile_id"],
        "profile_display_name": profile["display_name"],
    }


def validate_advanced_inputs(overrides) -> dict:
    """Validate optional advanced_overrides dict (rejecting derived/basic/unknown keys and invalid values)."""
    if overrides is None:
        return {}
    if not isinstance(overrides, dict):
        raise InputPreparationError("INVALID_ADVANCED_OVERRIDES", "advanced_overrides must be a JSON object.", field="advanced_overrides")

    validated = {}
    for k, v in overrides.items():
        if k in DERIVED_FEATURE_KEYS:
            raise InputPreparationError("DERIVED_OVERRIDE_NOT_ALLOWED", f"Derived feature '{k}' is read-only and cannot be overridden.", field=k)
        if k in BASIC_INPUT_KEYS:
            raise InputPreparationError("BASIC_OVERRIDE_NOT_ALLOWED", f"Primary input '{k}' must be supplied in 'inputs', not 'advanced_overrides'.", field=k)
        if k not in ALLOWED_ADVANCED_KEYS:
            raise InputPreparationError("UNKNOWN_ADVANCED_FIELD", f"Unrecognized advanced override field: '{k}'.", field=k)

        if k in BINARY_KEYS:
            validated[k] = _require_binary_flag(v, k)
        elif k == "carb_ratio":
            validated[k] = _require_finite_number(v, k, allow_negative=False, strictly_positive=True)
        elif k == "cgm_mean_1h":
            validated[k] = _require_finite_number(v, k, allow_negative=False, strictly_positive=True)
        elif k in NON_NEGATIVE_ADVANCED_KEYS:
            validated[k] = _require_finite_number(v, k, allow_negative=False)
        else:
            validated[k] = _require_finite_number(v, k, allow_negative=True)

    return validated


def validate_feature_vector(features: dict) -> list:
    """Validate the complete 23-feature dictionary for canonical completeness & cross-field consistency."""
    if not isinstance(features, dict):
        raise InputPreparationError("INVALID_FEATURE_VECTOR", "Feature vector must be a dictionary.")
    keys = list(features.keys())
    if keys != CANONICAL_FEATURES:
        raise InputPreparationError("INVALID_FEATURE_ORDER", "Feature vector does not match the exact 23-feature canonical order.")

    for fname in CANONICAL_FEATURES:
        val = features[fname]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise InputPreparationError("NON_FINITE_VALUE", f"Assembled feature '{fname}' is not a finite number.", field=fname)

    # Cross-field consistency rules (Section 11)
    if features["CGM"] <= 0.0:
        raise InputPreparationError("INVALID_VALUE_RANGE", "CGM must be positive.", field="CGM")
    if features["cgm_mean_1h"] <= 0.0:
        raise InputPreparationError("INCONSISTENT_CONTEXT", "cgm_mean_1h must be strictly positive.", field="cgm_mean_1h")
    if features["cgm_std_1h"] < 0.0:
        raise InputPreparationError("NEGATIVE_VALUE_NOT_ALLOWED", "cgm_std_1h must be non-negative.", field="cgm_std_1h")
    if features["carbs"] < 0.0 or features["carbs_sum_3h"] < 0.0:
        raise InputPreparationError("NEGATIVE_VALUE_NOT_ALLOWED", "Carbohydrate values must be non-negative.", field="carbs_sum_3h")
    if features["bolus_sum_3h"] < 0.0 or features["bolus_sum_24h"] < 0.0:
        raise InputPreparationError("NEGATIVE_VALUE_NOT_ALLOWED", "Historical bolus sums must be non-negative.", field="bolus_sum_3h")
    if features["bolus_sum_24h"] < features["bolus_sum_3h"]:
        raise InputPreparationError("INCONSISTENT_BOLUS_HISTORY", "bolus_sum_24h must be greater than or equal to bolus_sum_3h.", field="bolus_sum_24h")
    if features["carb_ratio"] <= 0.0:
        raise InputPreparationError("INVALID_VALUE_RANGE", "carb_ratio must be strictly positive.", field="carb_ratio")
    for bkey in BINARY_KEYS:
        if features[bkey] not in (0, 1, 0.0, 1.0):
            raise InputPreparationError("INVALID_BINARY_FLAG", f"Binary flag '{bkey}' must be 0 or 1.", field=bkey)

    # Check warnings (non-blocking educational range notices)
    warnings_list = []
    if features["CGM"] < 40.0 or features["CGM"] > 400.0:
        warnings_list.append("CGM is outside the observed training dataset range (40-400 mg/dL).")
    if features["carbs"] > 250.0:
        warnings_list.append("carbs is above the observed training dataset range (0-250 g).")
    return warnings_list
