"""End-to-end MLOps pipeline runner for MP189 Rooftop Solar Energy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mp189_solar.clean import run_cleaning
from mp189_solar.config import DEFAULT_PARAMS_PATH, load_params
from mp189_solar.findings import DEFAULT_FINDINGS_PATH
from mp189_solar.inspect_data import run_all_checks
from mp189_solar.monitor import run_monitoring_and_retrain
from mp189_solar.predict import DEFAULT_PREDICTIONS_PATH, predict_holdout
from mp189_solar.train import train_v1


def run_full_pipeline(
    params_path: str | Path = DEFAULT_PARAMS_PATH,
    findings_path: str | Path | None = DEFAULT_FINDINGS_PATH,
    predictions_path: str | Path = DEFAULT_PREDICTIONS_PATH,
) -> dict[str, Any]:
    """Execute inspect -> clean -> train (v1) -> monitor/retrain (v2) -> holdout predict."""
    params = load_params(params_path)
    inspect_report = run_all_checks(params)
    clean_train, clean_later = run_cleaning(params_path)
    train_summary = train_v1(params_path=params_path, findings_path=findings_path)
    monitor_summary = run_monitoring_and_retrain(
        params_path=params_path,
        findings_path=findings_path,
    )
    # Generate holdout predictions using the final @champion (v1 or promoted v2).
    preds_df = predict_holdout(params_path=params_path, output_path=predictions_path)

    return {
        "inspect": {
            "rows_train": inspect_report["rows_train"],
            "rows_later": inspect_report["rows_later"],
            "rows_holdout": inspect_report["rows_holdout"],
        },
        "clean": {
            "clean_train_shape": list(clean_train.shape),
            "clean_later_shape": list(clean_later.shape),
        },
        "train_v1": train_summary,
        "monitoring": monitor_summary,
        "predictions_rows": len(preds_df),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full MP189 MLOps pipeline end-to-end.")
    parser.add_argument("--params", default=str(DEFAULT_PARAMS_PATH), help="Path to params.yaml")
    parser.add_argument(
        "--findings",
        default=str(DEFAULT_FINDINGS_PATH),
        help="Path to findings.yaml",
    )
    parser.add_argument(
        "--predictions",
        default=str(DEFAULT_PREDICTIONS_PATH),
        help="Path to write holdout predictions CSV",
    )
    args = parser.parse_args()

    result = run_full_pipeline(
        params_path=args.params,
        findings_path=args.findings,
        predictions_path=args.predictions,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
