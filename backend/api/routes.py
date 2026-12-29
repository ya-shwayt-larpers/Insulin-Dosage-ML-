"""All Seven /api/* Endpoints (Phase 4)."""
import json, sys
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse

from backend.config import API_VERSION, DEPLOYMENT_MODE, EDUCATIONAL_DISCLAIMER, INSTALLATION_ID, PHASE3_RUN_DIR, RELEASE_VERSION
from backend.middleware.local_access import sanitize_error_body
from backend.services.metadata_service import get_public_models, get_public_profiles

if str(PHASE3_RUN_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE3_RUN_DIR))

from input_preparation import InputPreparationError, parse_strict_json

router = APIRouter(prefix="/api")

_VALIDATION_422_CODES = {
    "MISSING_REQUIRED_INPUT", "MISSING_INPUTS", "MISSING_PROFILE", "UNKNOWN_PROFILE",
    "INVALID_MODEL_ID", "INVALID_TIME_FORMAT", "INVALID_NUMERIC_TYPE",
    "NEGATIVE_VALUE_NOT_ALLOWED", "INVALID_VALUE_RANGE", "NON_FINITE_VALUE",
    "UNKNOWN_FIELD", "UNKNOWN_ADVANCED_FIELD", "INVALID_ADVANCED_OVERRIDES",
    "DERIVED_OVERRIDE_NOT_ALLOWED", "BASIC_OVERRIDE_NOT_ALLOWED",
    "INCONSISTENT_BOLUS_HISTORY", "INCONSISTENT_CONTEXT", "INVALID_BINARY_FLAG",
    "INVALID_SIMULATION_STATUS", "INVALID_REQUEST", "MODEL_ID_NOT_ALLOWED",
}


async def _parse_strict_post_body(request: Request) -> tuple:
    """Parse raw request bytes strictly before framework coercion. Returns (payload, error_response)."""
    req_id = getattr(request.state, "request_id", "unknown")
    raw_bytes = getattr(request.state, "raw_body", None)
    if raw_bytes is None:
        raw_bytes = await request.body()
    if not raw_bytes or not raw_bytes.strip():
        return None, JSONResponse(
            status_code=400,
            content=sanitize_error_body(req_id, "EMPTY_REQUEST_BODY", "Request body must not be empty."),
        )
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None, JSONResponse(
            status_code=400,
            content=sanitize_error_body(req_id, "INVALID_JSON", "Request body must be valid UTF-8 JSON."),
        )
    try:
        payload = parse_strict_json(raw_text)
    except InputPreparationError as err:
        return None, JSONResponse(
            status_code=400,
            content=sanitize_error_body(req_id, err.error_code, err.error_message, field=err.field),
        )
    if not isinstance(payload, dict):
        return None, JSONResponse(
            status_code=400,
            content=sanitize_error_body(req_id, "INVALID_JSON", "Request body must be a JSON object."),
        )
    return payload, None


def _map_error_status(error_code: str) -> int:
    if error_code in ("INVALID_JSON", "DUPLICATE_KEYS", "EMPTY_REQUEST_BODY"):
        return 400
    if error_code in ("WORKER_TIMEOUT", "INFERENCE_TIMEOUT"):
        return 504
    if error_code in ("WORKER_UNAVAILABLE", "SERVICE_UNAVAILABLE", "QUEUE_SATURATED", "ARTIFACT_INTEGRITY_ERROR"):
        return 503
    if error_code in _VALIDATION_422_CODES:
        return 422
    return 500


@router.get("/health")
async def get_health(request: Request):
    req_id = getattr(request.state, "request_id", "unknown")
    inf_svc = request.app.state.inference_service
    eval_svc = request.app.state.evaluation_service
    snap = inf_svc.get_health_snapshot()

    body = {
        "success": snap["status"] != "unavailable",
        "request_id": req_id,
        "status": snap["status"],
        "api_version": API_VERSION,
        "release_version": RELEASE_VERSION,
        "installation_id": INSTALLATION_ID,
        "deployment_mode": DEPLOYMENT_MODE,
        "total_primary_models": snap["total_primary_models"],
        "ready_model_count": snap["ready_model_count"],
        "workers": snap["workers"],
        "models_available": snap["models_available"],
        "evaluation_available": eval_svc.is_available,
        "synthetic_profiles_available": True,
        "startup_time_ms": snap["startup_time_ms"],
    }
    code = 200 if snap["status"] in ("ready", "degraded") else 503
    return JSONResponse(status_code=code, content=body)


@router.get("/models")
async def get_models(request: Request):
    req_id = getattr(request.state, "request_id", "unknown")
    snap = request.app.state.inference_service.get_health_snapshot()
    data = get_public_models(snap["models_available"])
    data["request_id"] = req_id
    return JSONResponse(status_code=200, content=data)


@router.get("/profiles")
async def get_profiles(request: Request):
    req_id = getattr(request.state, "request_id", "unknown")
    data = get_public_profiles()
    data["request_id"] = req_id
    return JSONResponse(status_code=200, content=data)


@router.post("/features/preview")
async def post_features_preview(request: Request):
    req_id = getattr(request.state, "request_id", "unknown")
    payload, err = await _parse_strict_post_body(request)
    if err is not None:
        return err
    if "model_id" in payload:
        return JSONResponse(
            status_code=422,
            content=sanitize_error_body(req_id, "MODEL_ID_NOT_ALLOWED", "model_id must be omitted from /api/features/preview.", field="model_id"),
        )
    res = request.app.state.inference_service.preview_features_sync(payload, request_id=req_id)
    if not res.get("success"):
        ec = res.get("error_code", "VALIDATION_ERROR")
        return JSONResponse(
            status_code=_map_error_status(ec),
            content=sanitize_error_body(req_id, ec, res.get("error_message", "Invalid input."), field=res.get("field")),
        )
    res["disclaimer"] = EDUCATIONAL_DISCLAIMER
    return JSONResponse(status_code=200, content=res)


@router.post("/predict")
async def post_predict(request: Request):
    req_id = getattr(request.state, "request_id", "unknown")
    payload, err = await _parse_strict_post_body(request)
    if err is not None:
        return err
    if "model_id" not in payload or payload["model_id"] is None:
        return JSONResponse(
            status_code=422,
            content=sanitize_error_body(req_id, "INVALID_MODEL_ID", "model_id is required for /api/predict.", field="model_id"),
        )
    res = await request.app.state.inference_service.predict_one(payload, request_id=req_id)
    if not res.get("success"):
        ec = res.get("error_code", "PREDICTION_ERROR")
        return JSONResponse(
            status_code=_map_error_status(ec),
            content=sanitize_error_body(req_id, ec, res.get("error_message", "Prediction failed."), field=res.get("field"), model_id=res.get("model_id")),
        )
    return JSONResponse(status_code=200, content=res)


@router.post("/predict-all")
async def post_predict_all(request: Request):
    req_id = getattr(request.state, "request_id", "unknown")
    payload, err = await _parse_strict_post_body(request)
    if err is not None:
        return err
    if "model_id" in payload:
        return JSONResponse(
            status_code=422,
            content=sanitize_error_body(req_id, "MODEL_ID_NOT_ALLOWED", "model_id must be omitted from /api/predict-all.", field="model_id"),
        )
    res = await request.app.state.inference_service.predict_all(payload, request_id=req_id)

    # Input validation error returned before batching
    if res.get("success") is False and "operation" not in res:
        ec = res.get("error_code", "VALIDATION_ERROR")
        return JSONResponse(
            status_code=_map_error_status(ec),
            content=sanitize_error_body(req_id, ec, res.get("error_message", "Invalid input."), field=res.get("field")),
        )

    batch_status = res.get("status", "error")
    if batch_status in ("ok", "partial"):
        return JSONResponse(status_code=200, content=res)

    # Complete failure: check whether timeout or unavailable
    err_codes = {r.get("error_code") for r in res.get("results", []) if not r.get("success")}
    if err_codes == {"WORKER_TIMEOUT"}:
        return JSONResponse(status_code=504, content=res)
    return JSONResponse(status_code=503, content=res)


@router.get("/evaluation")
async def get_evaluation(request: Request):
    req_id = getattr(request.state, "request_id", "unknown")
    eval_svc = request.app.state.evaluation_service
    if not eval_svc.is_available:
        return JSONResponse(
            status_code=503,
            content=sanitize_error_body(req_id, "EVALUATION_UNAVAILABLE", "Team evaluation resource is currently unavailable."),
        )
    # Serve exact original bytes without parsing or reserializing!
    return Response(content=eval_svc.get_raw_bytes(), media_type="application/json", status_code=200)
