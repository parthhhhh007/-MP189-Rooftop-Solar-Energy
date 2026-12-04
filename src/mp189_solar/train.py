"""Model training, MLflow tracking, and @champion registration for MP189."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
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

from mp189_solar.clean import clean_dataset
from mp189_solar.config import DEFAULT_PARAMS_PATH, compute_file_sha256, load_params
from mp189_solar.findings import DEFAULT_FINDINGS_PATH, update_findings_tracking


def build_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> ColumnTransformer:
    """Create a reproducible preprocessing ColumnTransformer for solar features."""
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
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, list(numeric_columns)),
            ("cat", categorical_transformer, list(categorical_columns)),
        ],
        remainder="drop",
    )


def build_model_configs(random_state: int = 42) -> dict[str, tuple[Any, dict[str, Any]]]:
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
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1,
            ),
            {
                "model_type": "RandomForestRegressor",
                "n_estimators": 200,
                "max_depth": 12,
                "min_samples_leaf": 2,
                "random_state": random_state,
            },
        ),
        "gradient_boosting": (
            GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                random_state=random_state,
            ),
            {
                "model_type": "GradientBoostingRegressor",
                "n_estimators": 200,
                "learning_rate": 0.05,
                "max_depth": 4,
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


def build_candidate_estimators(random_state: int = 42) -> dict[str, Any]:
    """Return candidate regression estimators keyed by family name."""
    return {name: est for name, (est, _) in build_model_configs(random_state).items()}


def build_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
    estimator: Any,
) -> Pipeline:
    """Build a preprocessing and regression Pipeline over numeric and categorical features."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
            ("regressor", estimator),
        ]
    )


def evaluate_regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, and R2 regression metrics."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_and_select_model(
    df: pd.DataFrame,
    params: dict[str, Any],
    stage: str = "v1",
    set_champion: bool = True,
    candidate_names: list[str] | None = None,
    data_sha256: str | None = None,
) -> dict[str, Any]:
    """Train candidate pipelines, log to MLflow, register the best, and optionally set @champion."""
    schema_cfg = params["schema"]
    train_cfg = params["training"]
    project_cfg = params.get("project", {})

    feature_cols = list(schema_cfg["feature_columns"])
    numeric_cols = list(schema_cfg["numeric_columns"])
    categorical_cols = list(schema_cfg["categorical_columns"])
    target_col = schema_cfg["target_col"]

    tracking_uri = str(train_cfg["mlflow_tracking_uri"])
    experiment_name = str(train_cfg["experiment_name"])
    registered_model_name = str(train_cfg["registered_model_name"])
    random_state = int(train_cfg.get("random_state", 42))
    test_size = float(train_cfg.get("test_size", 0.2))

    X = df[feature_cols]
    y = df[target_col]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient(tracking_uri=tracking_uri)

    configs = build_model_configs(random_state=random_state)
    if candidate_names is not None:
        configs = {k: v for k, v in configs.items() if k in candidate_names}

    best_result: dict[str, Any] | None = None
    runs_summary: list[dict[str, Any]] = []

    for model_name, (estimator, model_params) in configs.items():
        pipeline = build_pipeline(numeric_cols, categorical_cols, estimator)

        with mlflow.start_run(run_name=f"{stage}_{model_name}") as run:
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_val)
            metrics = evaluate_regression_metrics(y_val, preds)

            logged_params: dict[str, Any] = {
                "stage": stage,
                "model_family": model_name,
                "model_name": model_name,
                "random_state": random_state,
                "test_size": test_size,
                "train_rows": len(X_train),
                "val_rows": len(X_val),
                **model_params,
            }
            if data_sha256:
                logged_params["data_sha256"] = data_sha256
            mlflow.log_params(logged_params)

            mlflow.log_metrics(
                {
                    "val_mae": metrics["mae"],
                    "mae_val": metrics["mae"],
                    "val_rmse": metrics["rmse"],
                    "rmse_val": metrics["rmse"],
                    "val_r2": metrics["r2"],
                    "r2_val": metrics["r2"],
                }
            )
            mlflow.set_tags(
                {
                    "group_id": str(project_cfg.get("group_id", "G022")),
                    "problem_id": str(project_cfg.get("problem_id", "MP189")),
                    "stage": stage,
                    "model_family": model_name,
                }
            )
            model_info = mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )

            run_id = run.info.run_id
            runs_summary.append(
                {
                    "model_name": model_name,
                    "run_id": run_id,
                    "mae_val": metrics["mae"],
                    "rmse_val": metrics["rmse"],
                    "r2_val": metrics["r2"],
                }
            )

            if best_result is None or metrics["mae"] < best_result["val_mae"]:
                best_result = {
                    "model_family": model_name,
                    "run_id": run_id,
                    "model_uri": model_info.model_uri,
                    "val_mae": metrics["mae"],
                    "val_rmse": metrics["rmse"],
                    "val_r2": metrics["r2"],
                    "pipeline": pipeline,
                }

    if best_result is None:
        raise RuntimeError("No candidate models were trained.")

    mv = mlflow.register_model(
        model_uri=best_result["model_uri"],
        name=registered_model_name,
        tags={
            "stage": stage,
            "model_family": best_result["model_family"],
            "val_mae": f"{best_result['val_mae']:.6f}",
        },
    )
    version_str = str(mv.version)

    if set_champion:
        client.set_registered_model_alias(registered_model_name, "champion", version_str)

    return {
        "experiment_name": experiment_name,
        "best_run_id": best_result["run_id"],
        "registered_model_name": registered_model_name,
        "model_version": int(mv.version),
        "champion_version": int(mv.version) if set_champion else None,
        "best_model_family": best_result["model_family"],
        "val_mae": best_result["val_mae"],
        "val_rmse": best_result["val_rmse"],
        "val_r2": best_result["val_r2"],
        "pipeline": best_result["pipeline"],
        "runs": runs_summary,
    }


def _load_or_clean_train(params: dict[str, Any]) -> tuple[pd.DataFrame, str | None]:
    data_cfg = params["data"]
    raw_path = Path(data_cfg["raw_train_path"])
    clean_path = Path(data_cfg["clean_train_path"])
    data_sha256 = compute_file_sha256(raw_path) if raw_path.exists() else None

    if clean_path.exists():
        return pd.read_csv(clean_path), data_sha256

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Neither cleaned training data ({clean_path}) nor raw training data ({raw_path}) exists. "
            "Place train.csv in data/raw/ (or run `dvc pull`) and run `python -m mp189_solar.clean`."
        )
    raw_df = pd.read_csv(raw_path)
    cleaned = clean_dataset(raw_df, params, is_training=True)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(clean_path, index=False)
    return cleaned, data_sha256


def train_and_register(
    params_path: str | Path = DEFAULT_PARAMS_PATH,
    model_output_path: str | Path = "models/model.joblib",
    findings_path: str | Path | None = DEFAULT_FINDINGS_PATH,
) -> dict[str, Any]:
    """Train candidate models, log to MLflow, register best v1 as @champion, and save joblib."""
    params = load_params(params_path)
    clean_train, data_sha256 = _load_or_clean_train(params)
    result = train_and_select_model(
        clean_train,
        params,
        stage="v1",
        set_champion=True,
        data_sha256=data_sha256,
    )

    out_model = Path(model_output_path)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result["pipeline"], out_model)

    summary = {
        "experiment_name": result["experiment_name"],
        "best_run_id": result["best_run_id"],
        "best_model_name": result["best_model_family"],
        "best_model_family": result["best_model_family"],
        "best_mae_val": result["val_mae"],
        "val_mae": round(result["val_mae"], 6),
        "val_rmse": round(result["val_rmse"], 6),
        "val_r2": round(result["val_r2"], 6),
        "registered_model_name": result["registered_model_name"],
        "champion_version": result["champion_version"],
        "data_sha256": data_sha256,
        "runs": result["runs"],
    }

    if findings_path is not None and Path(findings_path).exists():
        update_findings_tracking(summary, findings_path=findings_path)

    return summary


def train_v1(
    params_path: str | Path = DEFAULT_PARAMS_PATH,
    findings_path: str | Path | None = DEFAULT_FINDINGS_PATH,
) -> dict[str, Any]:
    """Train v1 models on clean train.csv, register best as @champion, and update findings.yaml."""
    return train_and_register(params_path=params_path, findings_path=findings_path)


def predict_holdout(
    params_path: str | Path = DEFAULT_PARAMS_PATH,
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

    preds = np.clip(model.predict(holdout_df[feature_cols]), 0.0, None)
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
    parser = argparse.ArgumentParser(description="Train v1 MP189 rooftop solar regression model.")
    parser.add_argument("--params", default=str(DEFAULT_PARAMS_PATH), help="Path to params.yaml")
    parser.add_argument(
        "--findings",
        default=str(DEFAULT_FINDINGS_PATH),
        help="Path to findings.yaml to update tracking metadata",
    )
    parser.add_argument(
        "--no-update-findings",
        action="store_true",
        help="Skip updating reports/findings.yaml",
    )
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

    findings_target = None if args.no_update_findings else args.findings
    summary = train_v1(params_path=args.params, findings_path=findings_target)
    printable = {k: v for k, v in summary.items() if k != "runs"}
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
