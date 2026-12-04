"""Drift monitoring (PSI), group MAE evaluation, v2 retraining, and champion promotion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error

from mp189_solar.clean import clean_dataset
from mp189_solar.config import DEFAULT_PARAMS_PATH, load_params
from mp189_solar.findings import DEFAULT_FINDINGS_PATH, update_findings_monitoring
from mp189_solar.train import train_and_select_model


def compute_psi(
    expected: pd.Series | np.ndarray,
    actual: pd.Series | np.ndarray,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and actual arrays."""
    ref = pd.Series(expected).dropna().to_numpy(dtype=float)
    act = pd.Series(actual).dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    expected_counts, _ = np.histogram(ref, bins=edges)
    actual_counts, _ = np.histogram(act, bins=edges)

    expected_pct = np.where(expected_counts == 0, eps, expected_counts / expected_counts.sum())
    actual_pct = np.where(actual_counts == 0, eps, actual_counts / actual_counts.sum())

    psi_val = float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))
    return max(0.0, psi_val)


def compute_feature_psi(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    numeric_columns: list[str],
    bins: int = 10,
) -> dict[str, float]:
    """Compute PSI for each numeric feature between cleaned train and later datasets."""
    return {
        col: round(compute_psi(train_df[col], later_df[col], bins=bins), 6)
        for col in numeric_columns
    }


def compute_mae_by_group(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    group_col: str,
    target_col: str,
) -> dict[str, float]:
    """Compute MAE for each category in `group_col`."""
    results: dict[str, float] = {}
    preds_series = pd.Series(y_pred, index=df.index)
    for grp, grp_df in df.groupby(group_col, sort=True):
        mae = mean_absolute_error(grp_df[target_col], preds_series.loc[grp_df.index])
        results[str(grp)] = round(float(mae), 6)
    return results


def _resolve_v1_model_uri(params: dict[str, Any]) -> str:
    train_cfg = params["training"]
    tracking_uri = str(train_cfg["mlflow_tracking_uri"])
    model_name = str(train_cfg["registered_model_name"])

    client = MlflowClient(tracking_uri=tracking_uri)
    versions = client.search_model_versions(f"name='{model_name}'")
    v1_versions = [v for v in versions if v.tags.get("stage") == "v1"]
    if v1_versions:
        latest_v1 = max(v1_versions, key=lambda v: int(v.version))
        return f"models:/{model_name}/{latest_v1.version}"
    return f"models:/{model_name}@champion"


def _load_or_clean_dataset(
    clean_path: Path,
    raw_path: Path,
    params: dict[str, Any],
    is_training: bool,
) -> pd.DataFrame:
    if clean_path.exists():
        return pd.read_csv(clean_path)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing {clean_path} and {raw_path}. Place raw CSVs in data/raw/ and run cleaning."
        )
    raw_df = pd.read_csv(raw_path)
    cleaned = clean_dataset(raw_df, params, is_training=is_training)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(clean_path, index=False)
    return cleaned


def run_monitoring_and_retrain(
    params_path: str | Path = DEFAULT_PARAMS_PATH,
    findings_path: str | Path | None = DEFAULT_FINDINGS_PATH,
) -> dict[str, Any]:
    """Run drift checks (PSI), evaluate v1 on later data, retrain v2, and decide promotion."""
    params = load_params(params_path)
    data_cfg = params["data"]
    schema_cfg = params["schema"]
    train_cfg = params["training"]
    mon_cfg = params["monitoring"]

    train_clean = _load_or_clean_dataset(
        Path(data_cfg["clean_train_path"]),
        Path(data_cfg["raw_train_path"]),
        params,
        is_training=True,
    )
    later_clean = _load_or_clean_dataset(
        Path(data_cfg["clean_later_path"]),
        Path(data_cfg["raw_later_path"]),
        params,
        is_training=False,
    )

    numeric_cols = list(schema_cfg["numeric_columns"])
    feature_cols = list(schema_cfg["feature_columns"])
    target_col = str(schema_cfg["target_col"])
    date_col = str(schema_cfg["date_col"])
    id_col = str(schema_cfg["id_col"])
    group_col = str(params["checks"]["group_col"])

    psi_bins = int(mon_cfg.get("psi_bins", 10))
    later_train_fraction = float(mon_cfg.get("later_train_fraction", 0.7))
    min_improvement = float(mon_cfg.get("promotion_min_improvement", 0.05))

    # 1. Feature drift (PSI) between cleaned train and cleaned later data.
    psi_map = compute_feature_psi(train_clean, later_clean, numeric_cols, bins=psi_bins)
    most_drifted_feature = max(psi_map, key=psi_map.get)

    # 2. Load v1 and evaluate MAE by group on all of later_clean.
    tracking_uri = str(train_cfg["mlflow_tracking_uri"])
    experiment_name = str(train_cfg["experiment_name"])
    registered_model_name = str(train_cfg["registered_model_name"])

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient(tracking_uri=tracking_uri)

    v1_uri = _resolve_v1_model_uri(params)
    v1_model = mlflow.sklearn.load_model(v1_uri)

    later_preds_v1 = v1_model.predict(later_clean[feature_cols])
    mae_by_group = compute_mae_by_group(
        later_clean, later_preds_v1, group_col=group_col, target_col=target_col
    )
    worst_served_group = max(mae_by_group, key=mae_by_group.get)

    # 3. Chronological split of later_clean: first 70% adapt, last 30% check.
    sort_cols = [date_col, id_col] if id_col in later_clean.columns else [date_col]
    later_sorted = later_clean.sort_values(sort_cols).reset_index(drop=True)
    split_idx = int(len(later_sorted) * later_train_fraction)
    if split_idx <= 0 or split_idx >= len(later_sorted):
        raise ValueError(
            f"Invalid split index {split_idx} for later dataset of length {len(later_sorted)}."
        )

    later_adapt = later_sorted.iloc[:split_idx].copy()
    later_check = later_sorted.iloc[split_idx:].copy()

    v1_check_preds = v1_model.predict(later_check[feature_cols])
    mae_v1_on_check = float(mean_absolute_error(later_check[target_col], v1_check_preds))

    # 4. Retrain v2 on train_clean + first 70% of later_clean.
    combined_train = pd.concat([train_clean, later_adapt], ignore_index=True)
    v2_result = train_and_select_model(
        combined_train,
        params,
        stage="v2",
        set_champion=False,
    )
    v2_model = v2_result["pipeline"]
    v2_check_preds = v2_model.predict(later_check[feature_cols])
    mae_v2_on_check = float(mean_absolute_error(later_check[target_col], v2_check_preds))

    # 5. Promotion decision.
    rel_improvement = (
        (mae_v1_on_check - mae_v2_on_check) / mae_v1_on_check if mae_v1_on_check > 0 else 0.0
    )
    decision = "promote" if rel_improvement >= min_improvement else "keep"

    if decision == "promote":
        client.set_registered_model_alias(
            registered_model_name, "champion", str(v2_result["model_version"])
        )

    # Log monitoring summary to MLflow.
    with mlflow.start_run(run_name="monitoring_v1_vs_v2"):
        mlflow.log_params(
            {
                "psi_bins": psi_bins,
                "later_train_fraction": later_train_fraction,
                "promotion_min_improvement": min_improvement,
                "most_drifted_feature": most_drifted_feature,
                "worst_served_group": worst_served_group,
                "decision": decision,
                "v2_model_version": v2_result["model_version"],
            }
        )
        metrics_to_log: dict[str, float] = {
            "mae_v1_on_check": mae_v1_on_check,
            "mae_v2_on_check": mae_v2_on_check,
            "relative_improvement": rel_improvement,
        }
        for feat, val in psi_map.items():
            metrics_to_log[f"psi_{feat}"] = val
        for grp, val in mae_by_group.items():
            safe_grp = grp.lower().replace(" ", "_")
            metrics_to_log[f"mae_group_{safe_grp}"] = val
        mlflow.log_metrics(metrics_to_log)

    summary = {
        "psi": psi_map,
        "most_drifted_feature": most_drifted_feature,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served_group,
        "mae_v1_on_check": round(mae_v1_on_check, 6),
        "mae_v2_on_check": round(mae_v2_on_check, 6),
        "relative_improvement": round(rel_improvement, 6),
        "v2_model_version": v2_result["model_version"],
        "decision": decision,
    }

    if findings_path is not None and Path(findings_path).exists():
        update_findings_monitoring(summary, findings_path=findings_path)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run drift monitoring (PSI), group MAE evaluation, and v2 retraining."
    )
    parser.add_argument("--params", default=str(DEFAULT_PARAMS_PATH), help="Path to params.yaml")
    parser.add_argument(
        "--findings",
        default=str(DEFAULT_FINDINGS_PATH),
        help="Path to findings.yaml to update monitoring metadata",
    )
    parser.add_argument(
        "--no-update-findings",
        action="store_true",
        help="Skip updating reports/findings.yaml",
    )
    args = parser.parse_args()

    findings_target = None if args.no_update_findings else args.findings
    summary = run_monitoring_and_retrain(
        params_path=args.params,
        findings_path=findings_target,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
