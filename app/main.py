"""FastAPI prediction service for MP189 Rooftop Solar Energy (Kochi)."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from mlflow.tracking import MlflowClient

from app.logging_config import configure_json_logging
from app.schemas import HealthResponse, SolarPredictionRequest, SolarPredictionResponse
from mp189_solar.config import DEFAULT_PARAMS_PATH, load_params

logger = configure_json_logging()

DEFAULT_FEATURE_COLUMNS = [
    "panel_area_m2",
    "sunshine_hours",
    "temp_c",
    "dust_days",
    "panel_age_yr",
    "cloud_cover_pct",
    "roof_type",
    "area",
]


def _load_runtime_config() -> dict[str, Any]:
    params_path = Path(os.environ.get("PARAMS_PATH", str(DEFAULT_PARAMS_PATH)))
    params = load_params(params_path) if params_path.exists() else {}
    train_cfg = params.get("training", {})
    schema_cfg = params.get("schema", {})

    model_name = str(train_cfg.get("registered_model_name", "mp189-solar-regressor"))
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI",
        str(train_cfg.get("mlflow_tracking_uri", "sqlite:///mlflow.db")),
    )
    model_uri = os.environ.get("MODEL_URI", f"models:/{model_name}@champion")
    model_path = os.environ.get("MODEL_PATH", "")
    feature_columns = list(schema_cfg.get("feature_columns", DEFAULT_FEATURE_COLUMNS))

    return {
        "model_name": model_name,
        "tracking_uri": tracking_uri,
        "model_uri": model_uri,
        "model_path": model_path,
        "feature_columns": feature_columns,
    }


def load_model_for_service(cfg: dict[str, Any]) -> tuple[Any | None, str | None]:
    """Load the champion model from joblib path or MLflow model registry."""
    model_path = cfg.get("model_path")
    if model_path and Path(model_path).exists():
        model = joblib.load(model_path)
        return model, os.environ.get("MODEL_VERSION", "local")

    tracking_uri = cfg["tracking_uri"]
    model_uri = cfg["model_uri"]
    model_name = cfg["model_name"]

    if tracking_uri.startswith("sqlite:///"):
        db_file = Path(tracking_uri.removeprefix("sqlite:///"))
        if not db_file.exists():
            return None, None

    try:
        mlflow.set_tracking_uri(tracking_uri)
        model = mlflow.sklearn.load_model(model_uri)
        version: str | None = None
        if model_uri.startswith("models:/"):
            client = MlflowClient(tracking_uri=tracking_uri)
            if "@champion" in model_uri:
                mv = client.get_model_version_by_alias(model_name, "champion")
                version = str(mv.version)
        return model, version
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to load model on startup",
            extra={"model_uri": model_uri, "error": str(exc)},
        )
        return None, None


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = _load_runtime_config()
    app.state.config = cfg
    model, version = load_model_for_service(cfg)
    app.state.model = model
    app.state.model_version = version
    logger.info(
        "Service startup complete",
        extra={
            "model_loaded": model is not None,
            "model_uri": cfg["model_uri"],
            "model_version": version,
        },
    )
    yield


app = FastAPI(
    title="MP189 Rooftop Solar Energy API",
    version="1.0.0",
    description="FastAPI prediction service for rooftop solar energy output in Kochi (G022).",
    lifespan=lifespan,
    telemetry={"tracing": False, "logs": False, "metrics": False},
)


@app.middleware("http")
async def json_request_logging_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
    logger.info(
        "HTTP request handled",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "latency_ms": latency_ms,
        },
    )
    return response


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service and model readiness status."""
    model = getattr(app.state, "model", None)
    cfg = getattr(app.state, "config", _load_runtime_config())
    version = getattr(app.state, "model_version", None)
    loaded = model is not None
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_uri=cfg["model_uri"],
        model_version=version,
    )


@app.post("/predict", response_model=SolarPredictionResponse)
def predict(payload: SolarPredictionRequest) -> SolarPredictionResponse:
    """Predict daily rooftop solar energy output (kWh) for a validated input record."""
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Train and register @champion model first.",
        )

    cfg = getattr(app.state, "config", _load_runtime_config())
    feature_columns = cfg["feature_columns"]
    row_dict = payload.model_dump()
    features_df = pd.DataFrame([[row_dict[col] for col in feature_columns]], columns=feature_columns)

    raw_pred = float(model.predict(features_df)[0])
    predicted_kwh = round(max(0.0, raw_pred), 4)
    version = getattr(app.state, "model_version", None)

    logger.info(
        "Prediction computed",
        extra={
            "area": payload.area,
            "roof_type": payload.roof_type,
            "predicted_energy_kwh": predicted_kwh,
            "model_version": version,
        },
    )

    return SolarPredictionResponse(
        predicted_energy_kwh=predicted_kwh,
        model_name=cfg["model_name"],
        model_version=version,
    )
