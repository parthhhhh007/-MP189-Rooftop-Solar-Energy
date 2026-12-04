"""Unit and integration tests for MLflow training, registry, and holdout inference."""

from __future__ import annotations

from pathlib import Path
import shutil

import joblib
from mlflow import MlflowClient
import numpy as np
import pandas as pd
import yaml

from mp189_solar.clean import clean_dataset
from mp189_solar.config import compute_file_sha256, load_params
from mp189_solar.train import predict_holdout, train_and_register


def test_train_and_register_end_to_end(tmp_path: Path, monkeypatch) -> None:
    params = load_params("params.yaml")
    raw_train = tmp_path / "data" / "raw" / "train.csv"
    clean_train = tmp_path / "data" / "processed" / "train_clean.csv"
    holdout_path = tmp_path / "data" / "raw" / "holdout_features.csv"
    model_path = tmp_path / "models" / "model.joblib"
    findings_path = tmp_path / "reports" / "findings.yaml"
    preds_path = tmp_path / "predictions" / "holdout_predictions.csv"
    params_path = tmp_path / "params.yaml"
    mlflow_db = tmp_path / "mlflow.db"

    raw_train.parent.mkdir(parents=True, exist_ok=True)
    clean_train.parent.mkdir(parents=True, exist_ok=True)
    findings_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    n_rows = 40
    df = pd.DataFrame(
        {
            "record_id": [f"R{i:03d}" for i in range(n_rows)],
            "date": ["2026-01-01"] * n_rows,
            "panel_area_m2": rng.uniform(20.0, 80.0, n_rows),
            "sunshine_hours": rng.uniform(3.0, 11.0, n_rows),
            "temp_c": rng.uniform(20.0, 40.0, n_rows),
            "dust_days": rng.integers(0, 30, n_rows),
            "panel_age_yr": rng.uniform(0.5, 12.0, n_rows),
            "cloud_cover_pct": rng.integers(0, 90, n_rows),
            "roof_type": rng.choice(["flat", "sloped", "tin"], n_rows),
            "area": rng.choice(["Old City", "New Colony", "Industrial"], n_rows),
        }
    )
    df["energy_kwh"] = (
        0.5 * df["panel_area_m2"]
        + 2.0 * df["sunshine_hours"]
        - 0.3 * df["panel_age_yr"]
        + rng.normal(0.0, 0.5, n_rows)
    )
    df.to_csv(raw_train, index=False)

    cleaned = clean_dataset(df, params, is_training=True)
    cleaned.to_csv(clean_train, index=False)

    holdout_df = df.drop(columns=["energy_kwh"]).iloc[:10].copy()
    holdout_df.to_csv(holdout_path, index=False)

    shutil.copy("reports/findings.yaml", findings_path)

    params["data"]["raw_train_path"] = str(raw_train)
    params["data"]["clean_train_path"] = str(clean_train)
    params["data"]["holdout_path"] = str(holdout_path)
    params["training"]["mlflow_tracking_uri"] = f"sqlite:///{mlflow_db}"
    params_path.write_text(yaml.safe_dump(params), encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    summary = train_and_register(
        params_path=params_path,
        model_output_path=model_path,
        findings_path=findings_path,
    )

    assert len(summary["runs"]) == 4
    assert summary["champion_version"] == 1
    assert summary["data_sha256"] == compute_file_sha256(raw_train)
    assert model_path.exists()

    loaded_joblib = joblib.load(model_path)
    joblib_preds = loaded_joblib.predict(holdout_df[params["schema"]["feature_columns"]])
    assert len(joblib_preds) == 10

    client = MlflowClient(tracking_uri=f"sqlite:///{mlflow_db}")
    for run_info in summary["runs"]:
        run = client.get_run(run_info["run_id"])
        assert run.data.params["data_sha256"] == summary["data_sha256"]
        assert "mae_val" in run.data.metrics

    alias_mv = client.get_model_version_by_alias(
        params["training"]["registered_model_name"],
        "champion",
    )
    assert int(alias_mv.version) == 1
    assert alias_mv.run_id == summary["best_run_id"]

    updated_findings = yaml.safe_load(findings_path.read_text(encoding="utf-8"))
    assert updated_findings["tracking"] == {
        "experiment_name": params["training"]["experiment_name"],
        "best_run_id": summary["best_run_id"],
        "registered_model_name": params["training"]["registered_model_name"],
        "champion_version": 1,
    }
    # Ensure unrelated sections remain intact.
    assert updated_findings["group_id"] == "G022"
    assert updated_findings["data_issues"]["leaking_column"]["column"] == "meter_reading_kwh"

    preds_df = predict_holdout(params_path=params_path, output_path=preds_path)
    assert list(preds_df.columns) == ["record_id", "prediction"]
    assert len(preds_df) == 10
    assert preds_path.exists()
