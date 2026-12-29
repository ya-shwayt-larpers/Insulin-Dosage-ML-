"""Local Integration Layer connecting Phase 3 Input Preparation to Phase 2B Coordinator.
Read-only reuse of Phase 2B LocalInferenceCoordinator & long-lived native workers.
Zero FastAPI endpoints, zero model modifications, zero bytecode written to prior phases.
"""
import os, sys, uuid
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

RUN_DIR = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = RUN_DIR.parent
P2B_COMMON = PACKAGE_ROOT / "workers" / "common"

if str(RUN_DIR) not in sys.path:
    sys.path.insert(0, str(RUN_DIR))
if str(P2B_COMMON) not in sys.path:
    sys.path.insert(0, str(P2B_COMMON))

from coordinator import LocalInferenceCoordinator
from input_preparation import (
    InputPreparationError,
    list_profiles,
    prepare_inference_input,
)


class IsletLocalService:
    """Application-level local integration facade (Phase 3)."""

    def __init__(self, coordinator: LocalInferenceCoordinator = None):
        self._owns_coordinator = coordinator is None
        self.coordinator = coordinator or LocalInferenceCoordinator()

    def start(self, preload: bool = True, timeout_sec: float = 30.0) -> dict:
        return self.coordinator.start(preload=preload, timeout_sec=timeout_sec)

    def readiness(self, preload: bool = False) -> dict:
        return self.coordinator.readiness(preload=preload)

    def get_profiles(self) -> list:
        return list_profiles()

    def preview_features(self, payload, request_id: str = None) -> dict:
        req_id = request_id or f"prev-{uuid.uuid4().hex[:8]}"
        try:
            prep = prepare_inference_input(payload, require_model_id=False)
            return {"success": True, "request_id": req_id, **prep}
        except InputPreparationError as err:
            return err.to_dict(request_id=req_id)

    def predict_one(self, payload, request_id: str = None, timeout_sec: float = 15.0) -> dict:
        req_id = request_id or (payload.get("request_id") if isinstance(payload, dict) else None) or f"p3-{uuid.uuid4().hex[:8]}"
        raw_mid = payload.get("model_id") if isinstance(payload, dict) else None
        try:
            prep = prepare_inference_input(payload, require_model_id=True)
            model_id = payload["model_id"] if isinstance(payload, dict) else None
        except InputPreparationError as err:
            return err.to_dict(request_id=req_id, model_id=raw_mid)

        inf_resp = self.coordinator.predict_one(
            model_id=model_id,
            features=prep["features"],
            request_id=req_id,
            feature_source="synthetic",
            simulation_status=True,
            timeout_sec=timeout_sec,
        )
        if not inf_resp.get("success"):
            return inf_resp

        return {
            **inf_resp,
            "profile_id": prep["profile_id"],
            "profile_display_name": prep["profile_display_name"],
            "feature_preparation": {
                "validated_inputs": prep["validated_inputs"],
                "applied_overrides": prep["applied_overrides"],
                "feature_sources": prep["feature_sources"],
                "feature_preview": prep["feature_preview"],
                "validation_warnings": prep["validation_warnings"],
            },
            "disclaimer": "Educational university demonstration only. Historical bolus class prediction must never guide clinical insulin dosing.",
        }

    def predict_all(self, payload, request_id: str = None, timeout_sec: float = 15.0) -> dict:
        req_id = request_id or (payload.get("request_id") if isinstance(payload, dict) else None) or f"p3all-{uuid.uuid4().hex[:8]}"
        try:
            # Build the 23-feature vector ONCE and pass identically to all 6 models
            prep = prepare_inference_input(payload, require_model_id=False)
        except InputPreparationError as err:
            return err.to_dict(request_id=req_id)

        batch_resp = self.coordinator.predict_all(
            features=prep["features"],
            request_id=req_id,
            feature_source="synthetic",
            simulation_status=True,
            timeout_sec=timeout_sec,
        )
        return {
            **batch_resp,
            "profile_id": prep["profile_id"],
            "profile_display_name": prep["profile_display_name"],
            "feature_preparation": {
                "validated_inputs": prep["validated_inputs"],
                "applied_overrides": prep["applied_overrides"],
                "feature_sources": prep["feature_sources"],
                "feature_preview": prep["feature_preview"],
                "validation_warnings": prep["validation_warnings"],
            },
            "disclaimer": "Educational university demonstration only. Historical bolus class prediction must never guide clinical insulin dosing.",
        }

    def shutdown(self):
        if self._owns_coordinator:
            self.coordinator.shutdown()

    def __enter__(self):
        self.start(preload=True)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()
