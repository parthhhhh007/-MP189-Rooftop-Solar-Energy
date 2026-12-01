"""Unit tests for data quality checks and cleaning using synthetic DataFrames."""

from __future__ import annotations

import pandas as pd
import pytest

from mp189_solar.clean import clean_dataset, standardize_roof_type
from mp189_solar.config import load_params
from mp189_solar.inspect_data import (
    check_duplicate_rows,
    check_leaking_column,
    check_sentinel_value,
    check_spelling_variants,
    check_stuck_sensor,
    check_target_typos,
    check_unit_mixup,
)


def _sample_params() -> dict:
    return load_params("params.yaml")


def test_load_params_reads_yaml_safely() -> None:
    params = _sample_params()
    assert params["project"]["group_id"] == "G022"
    assert params["project"]["problem_id"] == "MP189"
    assert params["schema"]["target_col"] == "energy_kwh"


def test_standardize_roof_type_variants() -> None:
    raw = pd.Series(["flat", "fla.", "FLAT", " sloped ", "slo.", "TIN", "tin."])
    cleaned = standardize_roof_type(raw)
    assert list(cleaned) == ["flat", "flat", "flat", "sloped", "sloped", "tin", "tin"]


def test_clean_dataset_fixes_leaking_sentinel_stuck_and_typos() -> None:
    params = _sample_params()
    df = pd.DataFrame(
        {
            "record_id": ["R1", "R2", "R3", "R4"],
            "date": ["2026-01-01", "2026-02-10", "2026-03-01", "2026-03-02"],
            "panel_area_m2": [30.0, 35.0, 40.0, 45.0],
            "sunshine_hours": [6.0, 7.0, 999.0, 8.0],
            "temp_c": [25.0, 14.9, 30.0, 28.0],
            "dust_days": [5, 10, 12, 3],
            "panel_age_yr": [3.0, 4.0, 5.0, 2.0],
            "cloud_cover_pct": [20, 30, 40, 10],
            "roof_type": ["fla.", "TIN", " sloped ", "flat"],
            "area": ["Old City", "New Colony", "Industrial", "Old City"],
            "meter_reading_kwh": [25.0, 30.0, 35.0, 40.0],
            "energy_kwh": [25.0, 30.0, 350.0, 40.0],
        }
    )

    cleaned = clean_dataset(df, params, is_training=True)
    # Stuck row R2 (2026-02-10) dropped; R1, R3, R4 remain.
    assert len(cleaned) == 3
    assert "meter_reading_kwh" not in cleaned.columns
    assert set(cleaned["roof_type"]) == {"flat", "sloped"}
    # Sentinel 999.0 in R3 imputed with median of [6.0, 8.0] -> 7.0.
    assert cleaned.loc[cleaned["record_id"] == "R3", "sunshine_hours"].iloc[0] == pytest.approx(7.0)
    # Target typo 350.0 divided by 10 -> 35.0.
    assert cleaned.loc[cleaned["record_id"] == "R3", "energy_kwh"].iloc[0] == pytest.approx(35.0)


def test_seven_data_checks_detect_expected_anomalies() -> None:
    train_df = pd.DataFrame(
        {
            "record_id": [f"R{i}" for i in range(25)],
            "date": [f"2026-02-{5 + (i // 5):02d}" for i in range(25)],
            "panel_area_m2": [20.0 + i for i in range(25)],
            "sunshine_hours": [999.0 if i < 6 else 5.0 + (i % 4) for i in range(25)],
            "temp_c": [14.9 if i < 16 else 25.0 + i for i in range(25)],
            "roof_type": [["flat", "fla.", "FLAT", "sloped", "tin"][i % 5] for i in range(25)],
            "area": ["Old City", "New Colony", "Industrial"] * 8 + ["Old City"],
            "meter_reading_kwh": [10.0 + i for i in range(25)],
            "energy_kwh": [200.0 if i == 0 else 10.0 + i for i in range(25)],
        }
    )
    later_df = pd.DataFrame({"roof_type": ["flat", "sloped", "tin"]})
    holdout_df = train_df.drop(columns=["meter_reading_kwh", "energy_kwh"])

    assert check_leaking_column(train_df, holdout_df, "energy_kwh")["column"] == "meter_reading_kwh"
    assert check_unit_mixup(train_df, "area", ["panel_area_m2", "temp_c"])["present"] is False
    assert check_sentinel_value(train_df, ["sunshine_hours", "temp_c"]) == {
        "present": True,
        "column": "sunshine_hours",
        "value": 999.0,
        "count": 6,
    }
    assert check_duplicate_rows(train_df) == {"present": False, "count": None}
    stuck = check_stuck_sensor(train_df, "date", ["temp_c", "panel_area_m2"], min_run_rows=10)
    assert stuck["present"] is True and stuck["column"] == "temp_c"
    assert check_target_typos(train_df, "energy_kwh") == {"present": True, "count": 1}
    assert check_spelling_variants(train_df, later_df, ["roof_type"]) == {
        "present": True,
        "column": "roof_type",
        "true_levels": 3,
    }
