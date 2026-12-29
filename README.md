# Islet — Insulin Dose Level Classification (v2.1.0) · Render Deployment

Standalone Docker deployment package for **Islet (v2.1.0)** on **Render** (Free Tier Docker Web Service).

> **Educational Disclaimer:** Educational university demonstration only. Historical bolus class predictions using synthetic context must never be used to recommend or guide clinical insulin dosing.

## Architecture
- **Frontend:** Pre-built React 18 + Vite 6 static bundle (`frontend/dist/`) served directly by FastAPI.
- **Backend:** FastAPI + Uvicorn (`backend.app:app`) launched via `app.py` on `0.0.0.0:$PORT` (default `10000`).
- **Dual ML Workers (pre-built at Docker image build time via `uv`):**
  - `sk161`: `/opt/venvs/sk161/bin/python` (Python 3.12, `scikit-learn==1.6.1`) — `svm`, `nb`, `knn`, `rf`.
  - `sk190`: `/opt/venvs/sk190/bin/python` (Python 3.13, `scikit-learn==1.9.0`) — `lr`, `dt`.
- **Health Check:** `GET /api/health`

## Deploy on Render
1. Push this folder to a Git repository (Git LFS enabled for `*.joblib` via `.gitattributes` if desired, or standard Git since `private_models/rf/model.joblib` is 13.89 MB).
2. On Render, create a **New Web Service** (or **New Blueprint** using `render.yaml`) pointing to the repository with **Runtime: Docker** and **Plan: Free**.
3. Render builds the `Dockerfile`, pre-installs both worker environments, and starts `python -B app.py` on `0.0.0.0:$PORT`.
