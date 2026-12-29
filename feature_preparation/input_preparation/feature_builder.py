"""Deterministic 4-Input + Synthetic Context -> 23-Feature Builder (Phase 3)."""
import copy, math
from collections import OrderedDict
from .feature_provenance import describe_feature_sources
from .profiles import CANONICAL_FEATURES, get_profile
from .validators import (
    parse_strict_json,
    validate_advanced_inputs,
    validate_basic_inputs,
    validate_feature_vector,
)


def build_feature_vector(payload, require_model_id: bool = False) -> dict:
    """Build and validate the complete ordered 23-feature dict and provenance metadata.
    Never mutates the caller's input object.
    """
    if isinstance(payload, str):
        parsed = parse_strict_json(payload)
    else:
        parsed = copy.deepcopy(payload)

    basic = validate_basic_inputs(parsed, require_model_id=require_model_id)
    overrides = validate_advanced_inputs(parsed.get("advanced_overrides"))
    profile = get_profile(basic["profile_id"])
    ctx = profile["context_values"]

    # Step 1: Assemble historical/contextual features from selected synthetic profile
    raw = {}
    sources = {}

    cgm = basic["CGM"]
    carbs = basic["carbs"]
    prev_bolus = basic["prev_bolus"]
    decimal_hour = basic["hour"] + (basic["minute"] / 60.0)

    # Synthetic profile defaults (with CGM-coherent cgm_mean_1h)
    cgm_mean_default = cgm + float(ctx["cgm_mean_1h_offset"])
    if cgm_mean_default <= 0.0:
        cgm_mean_default = max(20.0, cgm)

    profile_values = {
        "cgm_delta_15m": float(ctx["cgm_delta_15m"]),
        "cgm_delta_30m": float(ctx["cgm_delta_30m"]),
        "cgm_delta_60m": float(ctx["cgm_delta_60m"]),
        "cgm_mean_1h": float(cgm_mean_default),
        "cgm_std_1h": float(ctx["cgm_std_1h"]),
        "bolus_sum_3h": float(ctx["bolus_sum_3h"]),
        "bolus_sum_24h": float(ctx["bolus_sum_24h"]),
        "carbs_sum_3h": float(ctx["carbs_sum_3h"]),
        "carb_ratio": float(ctx["carb_ratio"]),
        "patient_med_bolus": float(ctx["patient_med_bolus"]),
        "tod_med_bolus": float(ctx["tod_med_bolus"]),
        "is_weekend": int(ctx["is_weekend"]),
        "sleep_prev": int(ctx["sleep_prev"]),
        "exercise_prev": int(ctx["exercise_prev"]),
    }

    for k, v in profile_values.items():
        if k in overrides:
            raw[k] = overrides[k]
            sources[k] = "advanced_override"
        else:
            raw[k] = v
            sources[k] = "synthetic_profile"

    # Step 2: Direct user inputs
    raw["CGM"] = cgm
    sources["CGM"] = "user_input"
    raw["carbs"] = carbs
    sources["carbs"] = "user_input"
    raw["prev_bolus"] = prev_bolus
    sources["prev_bolus"] = "user_input"

    # Step 3: Verified derived features (full IEEE-754 precision, never rounded)
    raw["cgm_missing_flag"] = 0
    sources["cgm_missing_flag"] = "derived"
    raw["cgm_above_target"] = max(0.0, cgm - 110.0)
    sources["cgm_above_target"] = "derived"
    raw["has_carbs"] = 1 if carbs > 0.0 else 0
    sources["has_carbs"] = "derived"
    raw["hour_sin"] = math.sin(2.0 * math.pi * decimal_hour / 24.0)
    sources["hour_sin"] = "derived"
    raw["hour_cos"] = math.cos(2.0 * math.pi * decimal_hour / 24.0)
    sources["hour_cos"] = "derived"
    raw["est_meal_bolus"] = 0.0 if carbs == 0.0 else (carbs / raw["carb_ratio"])
    sources["est_meal_bolus"] = "derived"

    # Step 4: Canonical 23-feature ordering
    ordered_features = OrderedDict((fname, raw[fname]) for fname in CANONICAL_FEATURES)
    ordered_sources = OrderedDict((fname, sources[fname]) for fname in CANONICAL_FEATURES)

    # Step 5: Full feature vector validation
    val_warnings = validate_feature_vector(ordered_features)

    # Step 6: Build display preview from exact same vector
    preview = describe_feature_sources(ordered_features, ordered_sources)

    return {
        "schema_version": "3.0",
        "validated_inputs": {
            "CGM": basic["CGM"],
            "carbs": basic["carbs"],
            "prev_bolus": basic["prev_bolus"],
            "time_of_day": basic["time_of_day"],
        },
        "profile_id": basic["profile_id"],
        "profile_display_name": basic["profile_display_name"],
        "synthetic_context": True,
        "simulation_status": True,
        "applied_overrides": sorted(overrides.keys()),
        "features": dict(ordered_features),
        "feature_sources": dict(ordered_sources),
        "feature_preview": preview,
        "validation_warnings": val_warnings,
    }


def prepare_inference_input(payload, require_model_id: bool = False) -> dict:
    """Alias for build_feature_vector returning the complete prepared bundle."""
    return build_feature_vector(payload, require_model_id=require_model_id)
