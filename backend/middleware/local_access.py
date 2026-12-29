"""Localhost-Only Security, Request ID, Content-Type & Size-Limit Middleware (Phase 4)."""
import os
import uuid
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from backend.config import ALLOWED_HOSTS, ALLOWED_ORIGINS, MAX_REQUEST_BYTES


def _remote_hosting_enabled() -> bool:
    return os.getenv("ISLET_ALLOW_REMOTE") == "1" or bool(os.getenv("SPACE_ID"))


def sanitize_error_body(request_id: str, error_code: str, message: str, field: str = None, model_id=None) -> dict:
    body = {
        "success": False,
        "request_id": request_id,
        "error_code": error_code,
        "message": str(message)[:300],
    }
    if field is not None:
        body["field"] = field
    if model_id is not None:
        body["model_id"] = model_id
    return body


class LocalhostSecurityMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:10]}"
        request.state.request_id = req_id

        # 1 & 2. Strict Host & Origin validation (bypassed only when remote hosting is explicitly enabled)
        if not _remote_hosting_enabled():
            raw_host = (request.headers.get("host") or "").split(":")[0].lower()
            if raw_host not in ALLOWED_HOSTS:
                return JSONResponse(
                    status_code=400,
                    content=sanitize_error_body(req_id, "INVALID_HOST", "Disallowed Host header for localhost-only service."),
                    headers={"X-Request-ID": req_id},
                )

            origin = request.headers.get("origin")
            if origin is not None and origin not in ALLOWED_ORIGINS:
                return JSONResponse(
                    status_code=403,
                    content=sanitize_error_body(req_id, "DISALLOWED_ORIGIN", "Origin is not allowed by localhost policy."),
                    headers={"X-Request-ID": req_id},
                )

        # 3. For POST requests, enforce JSON content-type & body size limit
        if request.method == "POST":
            ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                return JSONResponse(
                    status_code=415,
                    content=sanitize_error_body(req_id, "UNSUPPORTED_MEDIA_TYPE", "Content-Type must be application/json."),
                    headers={"X-Request-ID": req_id},
                )
            clen = request.headers.get("content-length")
            if clen is not None:
                try:
                    if int(clen) > MAX_REQUEST_BYTES:
                        return JSONResponse(
                            status_code=413,
                            content=sanitize_error_body(req_id, "REQUEST_TOO_LARGE", f"Request body exceeds {MAX_REQUEST_BYTES} byte limit."),
                            headers={"X-Request-ID": req_id},
                        )
                except ValueError:
                    pass
            raw_body = await request.body()
            if len(raw_body) > MAX_REQUEST_BYTES:
                return JSONResponse(
                    status_code=413,
                    content=sanitize_error_body(req_id, "REQUEST_TOO_LARGE", f"Request body exceeds {MAX_REQUEST_BYTES} byte limit."),
                    headers={"X-Request-ID": req_id},
                )
            request.state.raw_body = raw_body

        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response
