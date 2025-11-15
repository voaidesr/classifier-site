"""FastAPI endpoint exposing the classifier."""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .classifier import InstrumentClassifier


def _default_models_dir() -> str:
    project_root = Path(__file__).resolve().parents[2]
    return str(project_root / "models")


def _frontend_dir() -> Path | None:
    override = os.getenv("FRONTEND_DIR")
    candidate = Path(override) if override else Path(__file__).resolve().parents[2] / "frontend"
    index_path = candidate / "index.html"
    return candidate if index_path.exists() else None


def _build_classifier() -> InstrumentClassifier:
    models_dir = os.getenv("MODELS_DIR", _default_models_dir())
    if not os.path.isdir(models_dir):
        raise RuntimeError(f"Models directory not found: {models_dir}")
    max_duration = os.getenv("MAX_DURATION_SECONDS")
    max_duration = float(max_duration) if max_duration else None
    return InstrumentClassifier(models_dir=models_dir, max_duration=max_duration)


_classifier = _build_classifier()


def create_app() -> FastAPI:
    app = FastAPI(title="Instrument Classifier API", version="0.1.0")

    origins_env = os.getenv("CORS_ORIGINS", "*")
    origins = [origin.strip() for origin in origins_env.split(",") if origin.strip()]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins if origins else ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", tags=["meta"])
    def health() -> dict:
        return {"status": "ok", "labels": _classifier.display_labels}

    @app.post("/predict", tags=["predict"])
    async def predict(file: UploadFile = File(...), topk: int = 4) -> dict:
        if not file.filename:
            raise HTTPException(status_code=400, detail="File name missing")
        if not file.content_type.startswith("audio"):
            raise HTTPException(status_code=415, detail="Unsupported file type")
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Empty file")
        try:
            result = _classifier.predict(data, topk=topk)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return result

    frontend_dir = _frontend_dir()
    if frontend_dir:
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app


app = create_app()
