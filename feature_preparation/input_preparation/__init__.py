"""Phase 3 Application-Level Input Preparation Package."""
from .exceptions import InputPreparationError
from .feature_builder import build_feature_vector, prepare_inference_input
from .feature_provenance import describe_feature_sources
from .profiles import CANONICAL_FEATURES, DEFAULT_PROFILE_ID, get_profile, list_profiles
from .validators import (
    ALLOWED_ADVANCED_KEYS,
    DERIVED_FEATURE_KEYS,
    PRIMARY_MODEL_IDS,
    parse_strict_json,
    validate_advanced_inputs,
    validate_basic_inputs,
    validate_feature_vector,
    validate_time_of_day,
)

__all__ = [
    "InputPreparationError",
    "CANONICAL_FEATURES",
    "DEFAULT_PROFILE_ID",
    "PRIMARY_MODEL_IDS",
    "ALLOWED_ADVANCED_KEYS",
    "DERIVED_FEATURE_KEYS",
    "list_profiles",
    "get_profile",
    "parse_strict_json",
    "validate_time_of_day",
    "validate_basic_inputs",
    "validate_advanced_inputs",
    "validate_feature_vector",
    "describe_feature_sources",
    "build_feature_vector",
    "prepare_inference_input",
]
