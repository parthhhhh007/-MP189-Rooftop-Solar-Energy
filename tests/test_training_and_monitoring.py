"""Unit and integration tests for training, MLflow registry, holdout prediction, and monitoring."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from mp189_solar.findings import load_findings
from mp189_solar.monitor import compute_psi, run_monitoring_and_retrain
from mp189_solar.predict import predict_holdout
from mp189_solar.train import train_v1


def _make_synthetic_solar_df(
    n_rows: int = 120,
    seed: int = 42,
    start_date: str = "2026-01-01",
    sunshine_shift: float = 0.0,
    area_bias: float = 0.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    areas = np.array(["Old City", "New Colony", "Industrial"])
    roofs = np.array(["flat", "sloped", "tin"])

    area = rng.choice(areas, size=n_rows)
    roof_type = rng.choice(roofs, size=n_rows)
    panel_area_m2 = rng.uniform(25.0, 80.0, size=n_rows)
    sunshine_hours = np.clip(rng.normal(7.0 + sunshine_shift, 1.5, size=n_rows), 1.0, 12.0)
    temp_c = rng.uniform(22.0, 38.0, size=n_rows)
    dust_days = rng.integers(0, 25, size=n_rows)
    panel_age_yr = rng.uniform(0.5, 12.0, size=n_rows)
    cloud_cover_pct = rng.uniform(5.0, 80.0, size=n_rows)
    dates = pd.date_range(start_date, periods=n_rows, freq="D").strftime("%Y-%m-%d")

    roof_bonus = np.where(roof_type == "sloped", 2.0, np.where(roof_type == "flat", 1.0, 0.0))
    group_shift = np.where(area == "Industrial", area_bias, 0.0)
    energy_kwh = (
        0.45 * panel_area_m2
        + 2.2 * sunshine_hours
        - 0.15 * dust_days
        - 0.3 * panel_age_yr
        - 0.05 * cloud_cover_pct
        + roof_bonus
        + group_shift
        + rng.normal(0.0, 1.0, size=n_rows)
    )

    return pd.DataFrame(
        {
            "record_id": [f"R{i:04d}" for i in range(n_rows)],
            "date": dates,
            "panel_area_m2": np.round(panel_area_m2, 2),
            "sunshine_hours": np.round(sunshine_hours, 2),
            "temp_c": np.round(temp_c, 2),
            "dust_days": dust_days,
            "panel_age_yr": np.round(panel_age_yr, 2),
            "cloud_cover_pct": np.round(cloud_cover_pct, 1),
            "roof_type": roof_type,
            "area": area,
            "energy_kwh": np.round(np.clip(energy_kwh, 1.0, 99.0), 3),
        }
    )


def _setup_temp_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    repo_root = Path.cwd()
    params = yaml.safe_load((repo_root / "params.yaml").read_text(encoding="utf-8"))

    train_df = _make_synthetic_solar_df(n_rows=100, seed=10, start_date="2026-01-01")
    later_df = _make_synthetic_solar_df(
        n_rows=60,
        seed=99,
        start_date="2026-06-01",
        sunshine_shift=2.5,
        area_bias=8.0,
    )
    holdout_df = _make_synthetic_solar_df(n_rows=20, seed=123, start_date="2026-09-01").drop(
        columns=["energy_kwh"]
    )

    processed_dir = tmp_path / "data" / "processed"
    raw_dir = tmp_path / "data" / "raw"
    reports_dir = tmp_path / "reports"
    processed_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    reports_dir.mkdir(parents=True)

    train_clean_path = processed_dir / "train_clean.csv"
    later_clean_path = processed_dir / "later_clean.csv"
    holdout_path = raw_dir / "holdout_features.csv"
    findings_path = reports_dir / "findings.yaml"

    train_df.to_csv(train_clean_path, index=False)
    later_df.to_csv(later_clean_path, index=False)
    holdout_df.to_csv(holdout_path, index=False)
    shutil.copy(repo_root / "reports" / "findings.yaml", findings_path)

    params["data"]["clean_train_path"] = str(train_clean_path)
    params["data"]["clean_later_path"] = str(later_clean_path)
    params["data"]["holdout_path"] = str(holdout_path)
    params["training"]["mlflow_tracking_uri"] = f"sqlite:///{tmp_path / 'mlflow.db'}"

    params_path = tmp_path / "params.yaml"
    params_path.write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    return params_path, findings_path


def test_compute_psi_detects_distribution_shift() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(10.0, 2.0, size=500)
    same = rng.normal(10.0, 2.0, size=500)
    shifted = rng.normal(15.0, 2.0, size=500)

    assert compute_psi(ref, same, bins=10) < 0.1
    assert compute_psi(ref, shifted, bins=10) > 0.5


def test_train_v1_predict_and_monitoring_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params_path, findings_path = _setup_temp_workspace(tmp_path, monkeypatch)

    train_summary = train_v1(params_path=params_path, findings_path=findings_path)
    assert train_summary["experiment_name"] == "mp189-rooftop-solar"
    assert train_summary["registered_model_name"] == "mp189-solar-regressor"
    assert train_summary["champion_version"] == 1
    assert train_summary["best_run_id"]

    pred_path = tmp_path / "predictions" / "holdout_predictions.csv"
    preds_df = predict_holdout(params_path=params_path, output_path=pred_path)
    assert pred_path.exists()
    assert list(preds_df.columns) == ["record_id", "energy_kwh"]
    assert len(preds_df) == 20
    assert (preds_df["energy_kwh"] >= 0.0).all()

    mon_summary = run_monitoring_and_retrain(
        params_path=params_path,
        findings_path=findings_path,
    )
    assert set(mon_summary["psi"].keys()) == {
        "panel_area_m2",
        "sunshine_hours",
        "temp_c",
        "dust_days",
        "panel_age_yr",
        "cloud_cover_pct",
    }
    assert mon_summary["most_drifted_feature"] == "sunshine_hours"
    assert set(mon_summary["mae_by_group"].keys()) == {"Old City", "New Colony", "Industrial"}
    assert mon_summary["worst_served_group"] in {"Old City", "New Colony", "Industrial"}
    assert mon_summary["decision"] in {"promote", "keep"}

    findings = load_findings(findings_path)
    assert findings["data_issues"]["leaking_column"]["column"] == "meter_reading_kwh"
    assert findings["tracking"]["best_run_id"] == train_summary["best_run_id"]
    assert findings["tracking"]["champion_version"] == 1
    assert findings["monitoring"]["decision"] == mon_summary["decision"]
    assert findings["monitoring"]["most_drifted_feature"] == "sunshine_hours"
