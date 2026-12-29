"""Thread-Safe FastAPI Wrapper Around Phase 3 IsletLocalService (Phase 4).
Provides bounded concurrency, atomic transaction locking, non-blocking health reporting,
and clean lifecycle management without modifying Phase 2B or Phase 3 modules.
"""
import asyncio, sys, threading, time
from backend.config import (
    INFERENCE_TIMEOUT_SEC,
    MAX_CONCURRENT_INFERENCE,
    PHASE2B_RUN_DIR,
    PHASE3_RUN_DIR,
)

for p in (str(PHASE3_RUN_DIR), str(PHASE2B_RUN_DIR / "common")):
    if p not in sys.path:
        sys.path.insert(0, p)

from integration import IsletLocalService


class ManagedInferenceService:
    def __init__(self, local_service: IsletLocalService = None, max_concurrent: int = MAX_CONCURRENT_INFERENCE):
        self.service = local_service or IsletLocalService()
        self._sem = threading.BoundedSemaphore(max_concurrent)
        self._tx_lock = threading.Lock()
        self._shutting_down = False
        self._started = False
        self._startup_ms = 0.0
        self._last_readiness = {}

    def start(self, preload: bool = True, timeout_sec: float = 30.0) -> dict:
        t0 = time.perf_counter()
        self._shutting_down = False
        self._last_readiness = self.service.start(preload=preload, timeout_sec=timeout_sec)
        self._startup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self._started = True
        return self._last_readiness

    def shutdown(self):
        self._shutting_down = True
        with self._tx_lock:
            self.service.shutdown()
            self._started = False

    def get_health_snapshot(self) -> dict:
        """Non-blocking health snapshot using worker process liveness + cached load counts."""
        workers_info = {}
        model_avail = {"lr": False, "svm": False, "dt": False, "nb": False, "knn": False, "rf": False}
        rt_models = {"sk161": ["svm", "nb", "knn", "rf"], "sk190": ["lr", "dt"]}

        for rid, handle in self.service.coordinator.workers.items():
            alive = handle.is_alive() and not self._shutting_down
            cached_r = self._last_readiness.get(rid, {})
            loaded = cached_r.get("loaded_models", []) if alive else []
            load_counts = cached_r.get("load_counts", {}) if alive else {}
            workers_info[rid] = {
                "ready": bool(alive and cached_r.get("success", False)),
                "loaded_models": loaded,
                "load_counts": load_counts,
            }
            for m in rt_models[rid]:
                model_avail[m] = bool(alive and m in loaded)

        ready_count = sum(1 for v in model_avail.values() if v)
        if ready_count == 6:
            status = "ready"
        elif ready_count > 0:
            status = "degraded"
        else:
            status = "unavailable"

        return {
            "status": status,
            "total_primary_models": 6,
            "ready_model_count": ready_count,
            "workers": workers_info,
            "models_available": model_avail,
            "startup_time_ms": self._startup_ms,
        }

    def preview_features_sync(self, payload: dict, request_id: str) -> dict:
        return self.service.preview_features(payload, request_id=request_id)

    def _run_serialized(self, fn, request_id: str, model_id=None):
        if self._shutting_down or not self._started:
            return {"success": False, "request_id": request_id, "model_id": model_id, "error_code": "SERVICE_UNAVAILABLE", "error_message": "Inference service is not ready."}
        if not self._sem.acquire(blocking=False):
            return {"success": False, "request_id": request_id, "model_id": model_id, "error_code": "QUEUE_SATURATED", "error_message": "Too many concurrent inference requests. Please retry shortly."}
        try:
            with self._tx_lock:
                if self._shutting_down:
                    return {"success": False, "request_id": request_id, "model_id": model_id, "error_code": "SERVICE_UNAVAILABLE", "error_message": "Inference service is shutting down."}
                return fn()
        finally:
            self._sem.release()

    async def predict_one(self, payload: dict, request_id: str, timeout_sec: float = INFERENCE_TIMEOUT_SEC) -> dict:
        return await asyncio.to_thread(
            self._run_serialized,
            lambda: self.service.predict_one(payload, request_id=request_id, timeout_sec=timeout_sec),
            request_id,
            payload.get("model_id") if isinstance(payload, dict) else None,
        )

    async def predict_all(self, payload: dict, request_id: str, timeout_sec: float = INFERENCE_TIMEOUT_SEC) -> dict:
        return await asyncio.to_thread(
            self._run_serialized,
            lambda: self.service.predict_all(payload, request_id=request_id, timeout_sec=timeout_sec),
            request_id,
            None,
        )
