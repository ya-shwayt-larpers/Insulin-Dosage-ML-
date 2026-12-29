"""Hugging Face Space Entry Point for Islet (v2.1.0).

Bootstraps the two isolated ML worker virtual environments (sk161 on Python 3.12
and sk190 on Python 3.13) using `uv` when not already configured, then serves
`backend.app:app` (FastAPI + pre-built React static bundle) via Uvicorn on port 7860.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("ISLET_ALLOW_REMOTE", "1")

APP_ROOT = Path(__file__).resolve().parent
VENV_BASE_DIR = Path(tempfile.gettempdir()) / "islet_venvs"

WORKER_SPECS = [
    {
        "name": "sk161",
        "env_var": "ISLET_SK161_PYTHON",
        "venv_name": "venv_sk161",
        "python_version": "3.12",
        "requirements_file": APP_ROOT / "requirements" / "requirements_sk161.txt",
    },
    {
        "name": "sk190",
        "env_var": "ISLET_SK190_PYTHON",
        "venv_name": "venv_sk190",
        "python_version": "3.13",
        "requirements_file": APP_ROOT / "requirements" / "requirements_sk190.txt",
    },
]


def _uv_command() -> list[str]:
    uv_bin = shutil.which("uv")
    if uv_bin:
        return [uv_bin]
    return [sys.executable, "-m", "uv"]


def _venv_python_path(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _bootstrap_worker_env(spec: dict) -> Path:
    existing = os.environ.get(spec["env_var"], "").strip()
    if existing:
        existing_path = Path(existing)
        print(f"[Islet] Using pre-configured {spec['env_var']}={existing_path}", flush=True)
        return existing_path

    venv_dir = VENV_BASE_DIR / spec["venv_name"]
    py_path = _venv_python_path(venv_dir)

    if py_path.is_file():
        print(f"[Islet] Reusing existing {spec['name']} worker environment at {py_path}", flush=True)
    else:
        VENV_BASE_DIR.mkdir(parents=True, exist_ok=True)
        uv_cmd = _uv_command()

        print(
            f"[Islet] Creating {spec['name']} worker venv (Python {spec['python_version']}) at {venv_dir}...",
            flush=True,
        )
        subprocess.run(
            [*uv_cmd, "venv", "--python", spec["python_version"], str(venv_dir)],
            check=True,
        )

        req_file = spec["requirements_file"]
        print(
            f"[Islet] Installing {spec['name']} dependencies from {req_file.name}...",
            flush=True,
        )
        subprocess.run(
            [*uv_cmd, "pip", "install", "--python", str(py_path), "-r", str(req_file)],
            check=True,
        )
        print(f"[Islet] Worker {spec['name']} ready at {py_path}", flush=True)

    os.environ[spec["env_var"]] = str(py_path)
    return py_path


def bootstrap_workers() -> None:
    print("[Islet] Checking isolated ML worker environments (sk161 + sk190)...", flush=True)
    for spec in WORKER_SPECS:
        _bootstrap_worker_env(spec)


def main() -> None:
    bootstrap_workers()

    port = int(os.environ.get("PORT", "7860"))
    host = "0.0.0.0"
    print(f"[Islet] Starting FastAPI server on http://{host}:{port} (workers=1)...", flush=True)

    import uvicorn

    uvicorn.run(
        "backend.app:app",
        host=host,
        port=port,
        workers=1,
    )


if __name__ == "__main__":
    main()
