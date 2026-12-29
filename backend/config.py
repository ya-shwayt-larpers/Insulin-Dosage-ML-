"""Portable Local FastAPI Backend Configuration (Islet Final Package)."""
import os
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import hashlib

API_VERSION = "4.0.0"
RELEASE_VERSION = "2.1.0"
DEPLOYMENT_MODE = "localhost"
BIND_HOST = "127.0.0.1"
BIND_PORT = 8000

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
INSTALLATION_ID = hashlib.sha256(str(PACKAGE_ROOT.resolve()).lower().encode("utf-8")).hexdigest()[:16]
RUN_DIR = PACKAGE_ROOT
PROJECT_ROOT = PACKAGE_ROOT

PHASE2B_RUN_DIR = PACKAGE_ROOT / "workers"
PHASE3_RUN_DIR = PACKAGE_ROOT / "feature_preparation"
DIST_DIR = PACKAGE_ROOT / "frontend" / "dist"

TEAM_EVALUATION_PATH = PACKAGE_ROOT / "evaluation" / "team_evaluation.json"
EXPECTED_EVALUATION_SHA256 = "2c1eac24ba9b48dd2b1f2d55aa19bd1ad534f219a09bc1996a520fdbf51d9874"

ALLOWED_HOSTS = {"localhost", "127.0.0.1", "testserver"}
ALLOWED_ORIGINS = {
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
}

MAX_REQUEST_BYTES = 16384
MAX_CONCURRENT_INFERENCE = 16
INFERENCE_TIMEOUT_SEC = 15.0

EDUCATIONAL_DISCLAIMER = (
    "Educational university demonstration only. Historical bolus class predictions "
    "using synthetic context must never be used to recommend or guide clinical insulin dosing."
)
