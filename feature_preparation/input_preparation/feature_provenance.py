"""Feature Provenance & Display Preview Builder (Phase 3)."""
from .profiles import CANONICAL_FEATURES, FEATURE_META_BY_NAME


def describe_feature_sources(features: dict, source_map: dict) -> list:
    """Build display-friendly 23-feature inspection records from the exact inference vector."""
    preview = []
    for fname in CANONICAL_FEATURES:
        meta = FEATURE_META_BY_NAME[fname]
        src = source_map[fname]
        preview.append({
            "position": meta["position"],
            "name": fname,
            "label": meta["label"],
            "value": features[fname],
            "unit": meta["unit"],
            "source": src,
            "explanation": meta["explanation"],
            "editable": meta["editable"],
            "derived": meta["derived"],
            "synthetic": src == "synthetic_profile",
        })
    return preview
