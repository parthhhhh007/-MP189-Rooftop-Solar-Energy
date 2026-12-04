"""Pydantic request and response schemas for MP189 solar energy prediction."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mp189_solar.config import DEFAULT_PARAMS_PATH, load_params


def _load_service_constraints() -> dict[str, Any]:
    params_path = Path(os.environ.get("PARAMS_PATH", str(DEFAULT_PARAMS_PATH)))
    if params_path.exists():
        params = load_params(params_path)
    else:
        params = {}
    service_cfg = params.get("service", {})
    clean_cfg = params.get("cleaning", {})
    return {
        "max_panel_area_m2": float(service_cfg.get("max_panel_area_m2", 95.0)),
        "min_panel_age_yr": float(service_cfg.get("min_panel_age_yr", 0.0)),
        "roof_type_aliases": clean_cfg.get(
            "roof_type_aliases",
            {"fla": "flat", "flat": "flat", "slo": "sloped", "sloped": "sloped", "tin": "tin"},
        ),
        "roof_type_levels": set(clean_cfg.get("roof_type_levels", ["flat", "sloped", "tin"])),
    }


_CONSTRAINTS = _load_service_constraints()


class SolarPredictionRequest(BaseModel):
    """Validated input feature payload for rooftop solar energy prediction."""

    model_config = ConfigDict(extra="forbid")

    panel_area_m2: float = Field(
        ...,
        gt=0.0,
        le=_CONSTRAINTS["max_panel_area_m2"],
        description="Solar panel area in square meters.",
    )
    sunshine_hours: float = Field(
        ...,
        ge=0.0,
        le=24.0,
        description="Daily sunshine duration in hours.",
    )
    temp_c: float = Field(
        ...,
        ge=-50.0,
        le=70.0,
        description="Ambient temperature in degrees Celsius.",
    )
    dust_days: float = Field(
        ...,
        ge=0.0,
        le=365.0,
        description="Days since last panel cleaning.",
    )
    panel_age_yr: float = Field(
        ...,
        ge=_CONSTRAINTS["min_panel_age_yr"],
        le=60.0,
        description="Age of solar panels in years.",
    )
    cloud_cover_pct: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Cloud cover percentage (0-100).",
    )
    roof_type: str = Field(..., min_length=1, description="Roof type (flat, sloped, tin).")
    area: str = Field(..., min_length=1, description="Locality/zone name in Kochi.")

    @field_validator("roof_type")
    @classmethod
    def validate_roof_type(cls, value: str) -> str:
        normalized = value.strip().lower().rstrip(".")
        aliases = _CONSTRAINTS["roof_type_aliases"]
        canonical = aliases.get(normalized)
        if canonical is None or canonical not in _CONSTRAINTS["roof_type_levels"]:
            allowed = sorted(_CONSTRAINTS["roof_type_levels"])
            raise ValueError(f"Unsupported roof_type '{value}'. Expected one of {allowed}.")
        return canonical

    @field_validator("area")
    @classmethod
    def validate_area(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("area must not be blank.")
        return cleaned


class SolarPredictionResponse(BaseModel):
    """Prediction response payload."""

    predicted_energy_kwh: float
    model_name: str
    model_version: str | None = None


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    model_loaded: bool
    model_uri: str
    model_version: str | None = None
