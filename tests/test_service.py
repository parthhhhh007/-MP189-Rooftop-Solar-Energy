"""Tests for the FastAPI prediction service, Pydantic validation, and JSON logging."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app.logging_config import JsonFormatter
from app.main import app


def _build_dummy_pipeline() -> Pipeline:
    df = pd.DataFrame(
        {
            "panel_area_m2": [30.0, 50.0, 70.0, 40.0],
            "sunshine_hours": [5.0, 8.0, 9.0, 6.0],
            "temp_c": [24.0, 30.0, 32.0, 27.0],
            "dust_days": [5, 10, 2, 15],
            "panel_age_yr": [2.0, 4.0, 1.0, 6.0],
            "cloud_cover_pct": [20.0, 10.0, 5.0, 40.0],
            "roof_type": ["flat", "sloped", "tin", "flat"],
            "area": ["Old City", "New Colony", "Industrial", "Old City"],
        }
    )
    y = np.array([22.0, 40.0, 55.0, 28.0])

    num_cols = [
        "panel_area_m2",
        "sunshine_hours",
        "temp_c",
        "dust_days",
        "panel_age_yr",
        "cloud_cover_pct",
    ]
    cat_cols = ["roof_type", "area"]
    pre = ColumnTransformer(
        [
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    pipe = Pipeline([("pre", pre), ("reg", Ridge())])
    pipe.fit(df, y)
    return pipe


def test_health_and_predict_without_model(monkeypatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///nonexistent_mlflow_test.db")
    monkeypatch.delenv("MODEL_PATH", raising=False)

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["model_loaded"] is False

        pred_resp = client.post(
            "/predict",
            json={
                "panel_area_m2": 45.0,
                "sunshine_hours": 8.0,
                "temp_c": 29.0,
                "dust_days": 5,
                "panel_age_yr": 3.0,
                "cloud_cover_pct": 20.0,
                "roof_type": "flat",
                "area": "Old City",
            },
        )
        assert pred_resp.status_code == 503


def test_health_and_predict_with_loaded_model(tmp_path: Path, monkeypatch) -> None:
    model_file = tmp_path / "model.joblib"
    joblib.dump(_build_dummy_pipeline(), model_file)

    monkeypatch.setenv("MODEL_PATH", str(model_file))
    monkeypatch.setenv("MODEL_VERSION", "1")

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_body = health_resp.json()
        assert health_body["status"] == "ok"
        assert health_body["model_loaded"] is True
        assert health_body["model_version"] == "1"

        # Accepts roof_type spelling variant "fla." and normalizes it.
        pred_resp = client.post(
            "/predict",
            json={
                "panel_area_m2": 50.0,
                "sunshine_hours": 8.5,
                "temp_c": 30.0,
                "dust_days": 4,
                "panel_age_yr": 2.5,
                "cloud_cover_pct": 15.0,
                "roof_type": "fla.",
                "area": "New Colony",
            },
        )
        assert pred_resp.status_code == 200
        pred_body = pred_resp.json()
        assert pred_body["predicted_energy_kwh"] > 0.0
        assert pred_body["model_name"] == "mp189-solar-regressor"
        assert pred_body["model_version"] == "1"


def test_predict_validation_rejects_out_of_bounds_inputs(tmp_path: Path, monkeypatch) -> None:
    model_file = tmp_path / "model.joblib"
    joblib.dump(_build_dummy_pipeline(), model_file)
    monkeypatch.setenv("MODEL_PATH", str(model_file))

    base_payload = {
        "panel_area_m2": 50.0,
        "sunshine_hours": 8.0,
        "temp_c": 29.0,
        "dust_days": 5,
        "panel_age_yr": 3.0,
        "cloud_cover_pct": 20.0,
        "roof_type": "flat",
        "area": "Old City",
    }

    invalid_cases = [
        {"panel_area_m2": 120.0},  # > max_panel_area_m2 (95.0)
        {"panel_age_yr": -1.0},    # < min_panel_age_yr (0.0)
        {"sunshine_hours": 999.0}, # sentinel / > 24
        {"cloud_cover_pct": 110.0},
        {"roof_type": "glass"},
        {"area": "   "},
    ]

    with TestClient(app) as client:
        for override in invalid_cases:
            payload = {**base_payload, **override}
            resp = client.post("/predict", json=payload)
            assert resp.status_code == 422, f"Expected 422 for {override}, got {resp.status_code}"


def test_json_formatter_emits_valid_json() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="mp189_service",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Prediction computed",
        args=(),
        exc_info=None,
    )
    record.status_code = 200
    formatted = formatter.format(record)
    parsed = json.loads(formatted)
    assert parsed["level"] == "INFO"
    assert parsed["message"] == "Prediction computed"
    assert parsed["status_code"] == 200
