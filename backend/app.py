"""Portable Integrated Islet Application Entry Point (Localhost Only — http://127.0.0.1:8000)."""
import os
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import DIST_DIR
from backend.main import create_app


def create_integrated_app(dist_dir: Path = None):
    target_dist = Path(dist_dir) if dist_dir else DIST_DIR
    app = create_app()

    @app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
    async def unknown_api_route(request: Request, rest: str):
        req_id = getattr(request.state, "request_id", None) or request.headers.get("X-Request-ID") or "req-404"
        return JSONResponse(
            status_code=404,
            content={
                "success": False,
                "request_id": req_id,
                "error_code": "ENDPOINT_NOT_FOUND",
                "message": "The requested API endpoint does not exist.",
            },
        )

    assets_dir = target_dist / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/islet.svg")
    async def serve_logo():
        return FileResponse(str(target_dist / "islet.svg"), media_type="image/svg+xml")

    @app.get("/pancreas.png")
    async def serve_pancreas():
        return FileResponse(str(target_dist / "pancreas.png"), media_type="image/png")

    @app.get("/")
    async def serve_index():
        index_path = target_dist / "index.html"
        if not index_path.is_file():
            return JSONResponse(
                status_code=503,
                content={
                    "success": False,
                    "error_code": "FRONTEND_BUILD_MISSING",
                    "message": "Frontend production build not found.",
                },
            )
        return FileResponse(str(index_path), media_type="text/html; charset=utf-8")

    return app


app = create_integrated_app()
