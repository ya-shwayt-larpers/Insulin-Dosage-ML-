"""Synthetic Historical Profile Loader (Phase 3)."""
import copy, json
from pathlib import Path
from .exceptions import InputPreparationError

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
PROFILES_PATH = CONFIG_DIR / "synthetic_profiles.json"
FEATURE_SCHEMA_PATH = CONFIG_DIR / "feature_schema.json"

_PROFILES_DATA = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
_PROFILES_BY_ID = {p["profile_id"]: p for p in _PROFILES_DATA["profiles"]}
DEFAULT_PROFILE_ID = _PROFILES_DATA["default_profile_id"]

_FEATURE_SCHEMA = json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
CANONICAL_FEATURES = list(_FEATURE_SCHEMA["canonical_order"])
FEATURE_META_BY_NAME = {f["name"]: f for f in _FEATURE_SCHEMA["features"]}


def list_profiles() -> list:
    """Return deep-copied list of all four synthetic profiles."""
    return copy.deepcopy(_PROFILES_DATA["profiles"])


def get_profile(profile_id: str) -> dict:
    """Return a deep copy of the requested synthetic profile (request-isolated)."""
    if not isinstance(profile_id, str) or not profile_id.strip():
        raise InputPreparationError("MISSING_PROFILE", "profile_id is required.", field="profile_id")
    if profile_id not in _PROFILES_BY_ID:
        raise InputPreparationError("UNKNOWN_PROFILE", "Requested profile_id is not a supported synthetic profile.", field="profile_id")
    return copy.deepcopy(_PROFILES_BY_ID[profile_id])
