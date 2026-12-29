"""Strict Input & Feature Validation for Phase 2B (Synthetic Inputs Only)."""
import json, math
from model_routes import FEATURE_NAMES, MODEL_ROUTES

SCHEMA_VERSION = "2B.1"
FEATURE_SET = set(FEATURE_NAMES)


class ValidationFailure(Exception):
    def __init__(self, error_code: str, error_message: str):
        super().__init__(error_message)
        self.error_code = error_code
        self.error_message = error_message


def parse_json_no_duplicates(raw_text: str):
    """Parse strict JSON rejecting NaN/Infinity constants and duplicate object keys."""
    def _reject_dups(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValidationFailure("DUPLICATE_KEYS", "Input JSON contains duplicate object keys.")
            obj[k] = v
        return obj

    def _reject_constant(val):
        raise ValidationFailure("NON_FINITE_VALUE", "Input JSON contains non-finite numeric constant.")

    try:
        return json.loads(raw_text, object_pairs_hook=_reject_dups, parse_constant=_reject_constant)
    except ValidationFailure:
        raise
    except Exception:
        raise ValidationFailure("INVALID_JSON", "Input payload is not valid strict JSON.")


def validate_model_id(model_id):
    if not isinstance(model_id, str) or model_id not in MODEL_ROUTES:
        raise ValidationFailure("INVALID_MODEL_ID", "Requested model_id is not a supported primary model.")
    return model_id


def validate_feature_object(features, feature_source="synthetic", simulation_status=True):
    """Validate a named 23-feature dict and return a canonical ordered list of floats/None.
    Distinguishes absent fields (rejected) from explicit null (permitted per contract).
    """
    if feature_source != "synthetic" or simulation_status is not True:
        raise ValidationFailure("UNSUPPORTED_FEATURE_SOURCE", "Phase 2B accepts synthetic test inputs only.")

    if not isinstance(features, dict):
        raise ValidationFailure("INVALID_FEATURE_TYPE", "Features payload must be a JSON object mapping 23 feature names.")

    keys = set(features.keys())
    missing = FEATURE_SET - keys
    if missing:
        raise ValidationFailure("MISSING_FEATURES", f"Missing {len(missing)} required feature(s).")

    unknown = keys - FEATURE_SET
    if unknown:
        raise ValidationFailure("UNKNOWN_FEATURES", f"Received {len(unknown)} unrecognized feature name(s).")

    ordered_values = []
    for fname in FEATURE_NAMES:
        val = features[fname]
        if val is None:
            # Explicit null is allowed by contract (converted to NaN inside worker for model's own imputer/tree)
            ordered_values.append(None)
            continue
        # Reject booleans (in Python isinstance(True, int) is True!) and strings
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValidationFailure("INVALID_FEATURE_TYPE", "Feature values must be finite numbers or explicit null.")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValidationFailure("NON_FINITE_VALUE", "Feature values must be finite (no NaN or Infinity).")
        ordered_values.append(fval)

    return ordered_values


def make_error_response(request_id: str, model_id, error_code: str, error_message: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "request_id": str(request_id or "unknown"),
        "success": False,
        "model_id": model_id if (isinstance(model_id, str) or model_id is None) else None,
        "error_code": error_code,
        "error_message": str(error_message)[:300],
    }
