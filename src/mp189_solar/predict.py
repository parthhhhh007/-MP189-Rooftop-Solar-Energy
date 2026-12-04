"""Holdout prediction pipeline using the registered @champion MLflow model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from mp189_solar.clean import clean_dataset
from mp189_solar.config import DEFAULT_PARAMS_PATH, load_params

DEFAULT_PREDICTIONS_PATH = Path("predictions/holdout_predictions.csv")


def get_champion_model_uri(params: dict[str, Any], alias: str = "champion") -> str:
    """Return the MLflow model URI for the registered champion model."""
    model_name = params["training"]["registered_model_name"]
    return f"models:/{model_name}@{alias}"


def load_registered_model(
    params: dict[str, Any],
    model_uri: str | None = None,
) -> Any:
    """Load an MLflow sklearn model using tracking URI configured in params.yaml."""
    tracking_uri = str(params["training"]["mlflow_tracking_uri"])
    mlflow.set_tracking_uri(tracking_uri)
    uri = model_uri or get_champion_model_uri(params)
    return mlflow.sklearn.load_model(uri)


def predict_holdout(
    params_path: str | Path = DEFAULT_PARAMS_PATH,
    output_path: str | Path = DEFAULT_PREDICTIONS_PATH,
    model_uri: str | None = None,
) -> pd.DataFrame:
    """Generate holdout predictions with the @champion model and save to CSV."""
    params = load_params(params_path)
    data_cfg = params["data"]
    schema_cfg = params["schema"]

    holdout_df = pd.read_csv(data_cfg["holdout_path"])
    cleaned_holdout = clean_dataset(holdout_df, params, is_training=False)

    feature_cols = list(schema_cfg["feature_columns"])
    id_col = str(schema_cfg["id_col"])
    target_col = str(schema_cfg["target_col"])

    model = load_registered_model(params, model_uri=model_uri)
    preds = np.clip(model.predict(cleaned_holdout[feature_cols]), 0.0, None)

    out_df = pd.DataFrame(
        {
            id_col: cleaned_holdout[id_col],
            target_col: np.round(preds, 4),
        }
    )

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(dest, index=False)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate holdout predictions from @champion model.")
    parser.add_argument("--params", default=str(DEFAULT_PARAMS_PATH), help="Path to params.yaml")
    parser.add_argument(
        "--output",
        default=str(DEFAULT_PREDICTIONS_PATH),
        help="Output CSV path for holdout predictions",
    )
    parser.add_argument(
        "--model-uri",
        default=None,
        help="Optional MLflow model URI override (defaults to models:/<name>@champion)",
    )
    args = parser.parse_args()

    out_df = predict_holdout(
        params_path=args.params,
        output_path=args.output,
        model_uri=args.model_uri,
    )
    print(f"Saved {len(out_df)} holdout predictions to {args.output}")


if __name__ == "__main__":
    main()
