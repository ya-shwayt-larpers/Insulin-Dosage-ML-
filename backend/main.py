"""Islet Local FastAPI Application Entry Point (Phase 4 — Offline & Localhost Only)."""
import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router as api_router
from backend.config import ALLOWED_ORIGINS, API_VERSION, EDUCATIONAL_DISCLAIMER
from backend.lifespan import build_lifespan
from backend.middleware.error_handler import register_exception_handlers
from backend.middleware.local_access import LocalhostSecurityMiddleware
from backend.services.evaluation_service import EvaluationService
from backend.services.inference_service import ManagedInferenceService


def create_app(
    inference_service: ManagedInferenceService = None,
    evaluation_service: EvaluationService = None,
) -> FastAPI:
    app = FastAPI(
        title="Islet Local ML Inference API",
        version=API_VERSION,
        description=f"Localhost-only educational API for Islet Insulin Dosage Level Classification. {EDUCATIONAL_DISCLAIMER}",
        docs_url=None,       # Disabled to guarantee 100% offline operation (no CDN Swagger UI)
        redoc_url=None,      # Disabled to guarantee 100% offline operation (no CDN ReDoc)
        openapi_url="/openapi.json",
        lifespan=build_lifespan(inference_service=inference_service, evaluation_service=evaluation_service),
    )

    # Strict local CORS (no wildcard)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(ALLOWED_ORIGINS),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )
    app.add_middleware(LocalhostSecurityMiddleware)
    register_exception_handlers(app)
    app.include_router(api_router)
    return app


app = create_app()
