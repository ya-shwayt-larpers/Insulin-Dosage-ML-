"""FastAPI Application Lifespan (Startup Preload & Clean Worker Shutdown)."""
from contextlib import asynccontextmanager
from fastapi import FastAPI

from backend.services.evaluation_service import EvaluationService
from backend.services.inference_service import ManagedInferenceService


def build_lifespan(inference_service: ManagedInferenceService = None, evaluation_service: EvaluationService = None):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        inf_svc = inference_service or ManagedInferenceService()
        eval_svc = evaluation_service or EvaluationService()
        inf_svc.start(preload=True, timeout_sec=30.0)
        app.state.inference_service = inf_svc
        app.state.evaluation_service = eval_svc
        try:
            yield
        finally:
            inf_svc.shutdown()
    return lifespan
