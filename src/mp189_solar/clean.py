"""Data cleaning pipeline for MP189 rooftop solar datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mp189_solar.config import load_params


def standardize_roof_type(
    series: pd.Series,
    aliases: dict[str, str] | None = None,
) -> pd.Series:
    """Normalize roof_type whitespace, casing, and abbreviations into canonical labels."""
    mapping = aliases or {
        "fla": "flat",
        "flat": "flat",
        "slo": "sloped",
        "sloped": "sloped",
        "tin": "tin",
    }
    normalized = series.astype(str).str.strip().str.lower().str.rstrip(".")
    mapped = normalized.map(mapping)
    unknown = sorted(set(normalized[mapped.isna()]))
    if unknown:
        raise ValueError(f"Unrecognized roof_type values after normalization: {unknown}")
    return mapped


def clean_dataset(
    df: pd.DataFrame,
    params: dict[str, Any],
    is_training: bool = True,
) -> pd.DataFrame:
    """Apply reproducible cleaning rules configured in params.yaml to a DataFrame."""
    cleaned = df.copy()
    schema_cfg = params["schema"]
    clean_cfg = params["cleaning"]

    # 1. Drop duplicate rows when configured.
    if clean_cfg.get("drop_duplicates", True):
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # 2. Remove leaking columns that are unavailable at prediction time.
    leaking_cols = [c for c in schema_cfg.get("leaking_columns", []) if c in cleaned.columns]
    if leaking_cols:
        cleaned = cleaned.drop(columns=leaking_cols)

    # 3. Standardize categorical spelling variants.
    if "roof_type" in cleaned.columns:
        cleaned["roof_type"] = standardize_roof_type(
            cleaned["roof_type"],
            aliases=clean_cfg.get("roof_type_aliases"),
        )
    if "area" in cleaned.columns:
        cleaned["area"] = cleaned["area"].astype(str).str.strip()

    # 4. Replace sentinel placeholder values (e.g. sunshine_hours == 999.0).
    sentinel_cfg = clean_cfg["sentinel"]
    s_col = sentinel_cfg["column"]
    s_val = float(sentinel_cfg["value"])
    if s_col in cleaned.columns:
        mask_sentinel = cleaned[s_col] == s_val
        if mask_sentinel.any():
            cleaned.loc[mask_sentinel, s_col] = np.nan
            if sentinel_cfg.get("strategy", "impute_median") == "drop":
                cleaned = cleaned.dropna(subset=[s_col]).reset_index(drop=True)
            else:
                median_val = float(cleaned[s_col].median())
                cleaned[s_col] = cleaned[s_col].fillna(median_val)

    if is_training:
        # 5. Handle stuck sensor period in training data.
        stuck_cfg = clean_cfg["stuck_sensor"]
        stuck_col = stuck_cfg["column"]
        date_col = schema_cfg["date_col"]
        if stuck_col in cleaned.columns and date_col in cleaned.columns:
            in_stuck_window = (
                (cleaned[date_col] >= stuck_cfg["start_date"])
                & (cleaned[date_col] <= stuck_cfg["end_date"])
            )
            if in_stuck_window.any():
                if stuck_cfg.get("strategy", "drop") == "drop":
                    cleaned = cleaned.loc[~in_stuck_window].reset_index(drop=True)
                else:
                    cleaned.loc[in_stuck_window, stuck_col] = np.nan
                    cleaned[stuck_col] = cleaned[stuck_col].fillna(float(cleaned[stuck_col].median()))

        # 6. Fix 10x target typos.
        target_col = schema_cfg["target_col"]
        typo_cfg = clean_cfg["target_typo"]
        if target_col in cleaned.columns:
            max_valid = float(typo_cfg["max_valid_value"])
            divisor = float(typo_cfg["divisor"])
            typo_mask = cleaned[target_col] > max_valid
            cleaned.loc[typo_mask, target_col] = cleaned.loc[typo_mask, target_col] / divisor

    return cleaned


def run_cleaning(params_path: str | Path = "params.yaml") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean raw train.csv and later.csv and write outputs to data/processed/."""
    params = load_params(params_path)
    data_cfg = params["data"]

    raw_train = pd.read_csv(data_cfg["raw_train_path"])
    raw_later = pd.read_csv(data_cfg["raw_later_path"])

    clean_train = clean_dataset(raw_train, params, is_training=True)
    clean_later = clean_dataset(raw_later, params, is_training=False)

    out_train = Path(data_cfg["clean_train_path"])
    out_later = Path(data_cfg["clean_later_path"])
    out_train.parent.mkdir(parents=True, exist_ok=True)
    out_later.parent.mkdir(parents=True, exist_ok=True)

    clean_train.to_csv(out_train, index=False)
    clean_later.to_csv(out_later, index=False)
    return clean_train, clean_later


def main() -> None:
    clean_train, clean_later = run_cleaning()
    print(f"Saved clean train: {clean_train.shape}, clean later: {clean_later.shape}")


if __name__ == "__main__":
    main()
