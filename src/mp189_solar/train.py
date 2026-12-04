"""Model training, MLflow tracking/registry, and holdout prediction for MP189."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Any

import joblib
import mlflow
import mlflow.pyfunc
import mlflow.sklearn
from mlflow import MlflowClient
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import yaml

from mp189_solar.config import compute_file_sha256, load_params


def build_model_configs(random_state: int) -> dict[str, tuple[Any, dict[str, Any]]]:
    """Return candidate regression estimators and their logged hyperparameters."""
    return {
        "ridge": (
            Ridge(alpha=1.0),
            {"model_type": "Ridge", "alpha": 1.0},
        ),
        "random_forest": (
            RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                random_state=random_state,
                n_jobs=-1,
            ),
            {
                "model_type": "RandomForestRegressor",
                "n_estimators": 200,
                "max_depth": 12,
                "random_state": random_state,
            },
        ),
        "gradient_boosting": (
            GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=random_state,
            ),
            {
                "model_type": "GradientBoostingRegressor",
                "n_estimators": 200,
                "learning_rate": 0.05,
                "max_depth": 3,
                "random_state": random_state,
            },
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.05,
                max_depth=6,
                random_state=random_state,
            ),
            {
                "model_type": "HistGradientBoostingRegressor",
                "max_iter": 200,
                "learning_rate": 0.05,
                "max_depth": 6,
                "random_state": random_state,
            },
        ),
    }


def build_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
    estimator: Any,
) -> Pipeline:
    """Build a preprocessing and regression Pipeline over numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", estimator),
        ]
    )


def update_findings_tracking(
    findings_path: str | Path,
    experiment_name: str,
    best_run_id: str,
    registered_model_name: str,
    champion_version: int,
) -> None:
    """Update the tracking section of reports/findings.yaml while preserving formatting."""
    path = Path(findings_path)
    text = path.read_text(encoding="utf-8")

    replacements = {
        "experiment_name": f'"{experiment_name}"',
        "best_run_id": f'"{best_run_id}"',
        "registered_model_name": f'"{registered_model_name}"',
        "champion_version": str(int(champion_version)),
    }

    lines = text.splitlines(keepends=True)
    in_tracking = False
    updated_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if re.match(r"^[a-zA-Z0-9_]+:\s*(#.*)?$", line):
            section_name = line.split(":", 1)[0].strip()
            in_tracking = section_name == "tracking"
            updated_lines.append(line)
            continue

        if in_tracking and stripped and not stripped.startswith("#"):
            match = re.match(r"^(\s+)([a-zA-Z0-9_]+):(.*)$", line)
            if match and match.group(2) in replacements:
                indent, key, rest = match.groups()
                comment_match = re.search(r"(\s+#.*)$", rest)
                comment = comment_match.group(1) if comment_match else ""
                newline = "\n" if line.endswith("\n") else ""
                updated_lines.append(f"{indent}{key}: {replacements[key]}{comment}{newline}")
                continue

        updated_lines.append(line)

    new_text = "".join(updated_lines)
    parsed = yaml.safe_load(new_text)
    if not isinstance(parsed, dict) or "tracking" not in parsed:
        raise ValueError(f"Failed to preserve valid YAML structure in {path}")
    path.write_text(new_text, encoding="utf-8")


def train_and_register(
    params_path: str | Path = "params.yaml",
    model_output_path: str | Path = "models/model.joblib",
    findings_path: str | Path = "reports/findings.yaml",
) -> dict[str, Any]:
    """Train candidate models, log to MLflow, register best v1 as @champion, and save joblib."""
    params = load_params(params_path)
    data_cfg = params["data"]
    schema_cfg = params["schema"]
    training_cfg = params["training"]

    raw_train_path = Path(data_cfg["raw_train_path"])
    clean_train_path = Path(data_cfg["clean_train_path"])
    if not raw_train_path.exists():
        raise FileNotFoundError(f"Raw training file not found: {raw_train_path}")
    if not clean_train_path.exists():
        raise FileNotFoundError(
            f"Cleaned training file not found: {clean_train_path}. "
            "Run `PYTHONPATH=src python -m mp189_solar.clean` first."
        )

    data_sha256 = compute_file_sha256(raw_train_path)
    df = pd.read_csv(clean_train_path)

    feature_cols = list(schema_cfg["feature_columns"])
    numeric_cols = list(schema_cfg["numeric_columns"])
    categorical_cols = list(schema_cfg["categorical_columns"])
    target_col = str(schema_cfg["target_col"])

    X = df[feature_cols]
    y = df[target_col]

    random_state = int(training_cfg.get("random_state", 42))
    test_size = float(training_cfg.get("test_size", 0.2))
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    tracking_uri = str(training_cfg["mlflow_tracking_uri"])
    experiment_name = str(training_cfg["experiment_name"])
    registered_model_name = str(training_cfg["registered_model_name"])

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    best_run_id: str | None = None
    best_model_name: str | None = None
    best_pipeline: Pipeline | None = None
    best_mae = float("inf")
    runs_summary: list[dict[str, Any]] = []

    for model_name, (estimator, model_params) in build_model_configs(random_state).items():
        pipeline = build_pipeline(numeric_cols, categorical_cols, estimator)
        with mlflow.start_run(run_name=model_name) as run:
            mlflow.log_param("data_sha256", data_sha256)
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("test_size", test_size)
            mlflow.log_param("random_state", random_state)
            mlflow.log_params(model_params)

            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_val)

            mae_val = float(mean_absolute_error(y_val, preds))
            rmse_val = float(root_mean_squared_error(y_val, preds))
            r2_val = float(r2_score(y_val, preds))

            mlflow.log_metric("mae_val", mae_val)
            mlflow.log_metric("rmse_val", rmse_val)
            mlflow.log_metric("r2_val", r2_val)

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="cloudpickle",
            )

            run_id = run.info.run_id
            runs_summary.append(
                {
                    "model_name": model_name,
                    "run_id": run_id,
                    "mae_val": mae_val,
                    "rmse_val": rmse_val,
                    "r2_val": r2_val,
                }
            )

            if mae_val < best_mae:
                best_mae = mae_val
                best_run_id = run_id
                best_model_name = model_name
                best_pipeline = pipeline

    if best_run_id is None or best_pipeline is None:
        raise RuntimeError("No models were trained.")

    model_uri = f"runs:/{best_run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=registered_model_name)
    champion_version = int(mv.version)

    client = MlflowClient()
    client.set_registered_model_alias(registered_model_name, "champion", champion_version)

    out_model = Path(model_output_path)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, out_model)

    if Path(findings_path).exists():
        update_findings_tracking(
            findings_path=findings_path,
            experiment_name=experiment_name,
            best_run_id=best_run_id,
            registered_model_name=registered_model_name,
            champion_version=champion_version,
        )

    return {
        "experiment_name": experiment_name,
        "best_run_id": best_run_id,
        "best_model_name": best_model_name,
        "best_mae_val": best_mae,
        "registered_model_name": registered_model_name,
        "champion_version": champion_version,
        "data_sha256": data_sha256,
        "runs": runs_summary,
    }


def predict_holdout(
    params_path: str | Path = "params.yaml",
    output_path: str | Path = "predictions/holdout_predictions.csv",
    alias: str = "champion",
) -> pd.DataFrame:
    """Load the registered @alias model from MLflow and predict holdout_features.csv."""
    params = load_params(params_path)
    data_cfg = params["data"]
    schema_cfg = params["schema"]
    training_cfg = params["training"]

    mlflow.set_tracking_uri(str(training_cfg["mlflow_tracking_uri"]))
    registered_model_name = str(training_cfg["registered_model_name"])
    model_uri = f"models:/{registered_model_name}@{alias}"
    model = mlflow.pyfunc.load_model(model_uri)

    holdout_df = pd.read_csv(data_cfg["holdout_path"])
    id_col = str(schema_cfg["id_col"])
    feature_cols = list(schema_cfg["feature_columns"])

    preds = model.predict(holdout_df[feature_cols])
    result = pd.DataFrame(
        {
            "record_id": holdout_df[id_col],
            "prediction": preds,
        }
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="MP189 solar model training and holdout inference.")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml.")
    parser.add_argument(
        "--predict-holdout",
        action="store_true",
        help="Load @champion from MLflow and generate predictions/holdout_predictions.csv.",
    )
    args = parser.parse_args()

    if args.predict_holdout:
        preds_df = predict_holdout(params_path=args.params)
        print(f"Saved holdout predictions: {preds_df.shape}")
        return

    summary = train_and_register(params_path=args.params)
    print(
        f"Best model: {summary['best_model_name']} "
        f"(run_id={summary['best_run_id']}, mae_val={summary['best_mae_val']:.4f}, "
        f"champion_version={summary['champion_version']})"
    )


if __name__ == "__main__":
    main()
