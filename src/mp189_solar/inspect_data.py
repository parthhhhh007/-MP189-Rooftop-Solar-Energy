"""Programmatic detection of the seven data quality issues in train.csv."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mp189_solar.config import compute_file_sha256, load_params


def check_leaking_column(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_col: str,
    corr_threshold: float = 0.95,
) -> dict[str, Any]:
    """Detect columns absent at inference time that strongly leak the target."""
    train_only = sorted(set(train_df.columns) - set(holdout_df.columns) - {target_col})
    best_col: str | None = None
    best_corr = -1.0

    target = train_df[target_col]
    q1, q3 = target.quantile(0.25), target.quantile(0.75)
    iqr = q3 - q1
    valid_mask = target <= (q3 + 3.0 * iqr) if iqr > 0 else pd.Series(True, index=train_df.index)

    for col in train_only:
        if not pd.api.types.is_numeric_dtype(train_df[col]):
            continue
        sub = train_df.loc[valid_mask, [col, target_col]].dropna()
        if len(sub) < 3:
            continue
        corr = abs(float(sub[col].rank().corr(sub[target_col].rank())))
        if corr >= corr_threshold and corr > best_corr:
            best_col = col
            best_corr = corr

    if best_col is not None:
        return {"present": True, "column": best_col}
    return {"present": False, "column": None}


def check_unit_mixup(
    train_df: pd.DataFrame,
    group_col: str,
    numeric_cols: list[str],
    factors: tuple[int, ...] | list[int] = (10, 12, 60, 100, 1000),
) -> dict[str, Any]:
    """Detect if one category of group_col recorded a numeric column in another unit."""
    groups = train_df[group_col].dropna().unique()
    if len(groups) < 2:
        return {"present": False, "column": None, "group_value": None, "factor": None}

    for col in numeric_cols:
        medians = train_df.groupby(group_col)[col].median()
        if (medians <= 0).any():
            continue
        for grp, grp_med in medians.items():
            other_med = medians.drop(index=grp).median()
            if other_med == 0:
                continue
            ratio = float(grp_med / other_med)
            for factor in factors:
                if 0.75 * factor <= ratio <= 1.35 * factor:
                    return {
                        "present": True,
                        "column": col,
                        "group_value": str(grp),
                        "factor": int(factor),
                    }
                inv_ratio = 1.0 / ratio
                if 0.75 * factor <= inv_ratio <= 1.35 * factor:
                    return {
                        "present": True,
                        "column": col,
                        "group_value": str(grp),
                        "factor": round(1.0 / factor, 6),
                    }

    return {"present": False, "column": None, "group_value": None, "factor": None}


def check_sentinel_value(
    train_df: pd.DataFrame,
    numeric_cols: list[str],
    candidates: tuple[float, ...] | list[float] = (-1, -999, 999, 9999),
) -> dict[str, Any]:
    """Detect repeated sentinel placeholder numbers in numeric feature columns."""
    best_match: dict[str, Any] | None = None
    best_count = 0

    for col in numeric_cols:
        series = train_df[col].dropna()
        for candidate in candidates:
            cnt = int((series == candidate).sum())
            if cnt < 5:
                continue
            non_sentinel = series[series != candidate]
            if non_sentinel.empty:
                continue
            in_range = non_sentinel.min() <= candidate <= non_sentinel.max()
            if not in_range and cnt > best_count:
                val: int | float = float(candidate) if pd.api.types.is_float_dtype(series) else int(candidate)
                best_match = {
                    "present": True,
                    "column": col,
                    "value": val,
                    "count": cnt,
                }
                best_count = cnt

    if best_match is not None:
        return best_match
    return {"present": False, "column": None, "value": None, "count": None}


def check_duplicate_rows(train_df: pd.DataFrame) -> dict[str, Any]:
    """Count exact duplicate rows in the training DataFrame."""
    dup_count = int(train_df.duplicated().sum())
    if dup_count > 0:
        return {"present": True, "count": dup_count}
    return {"present": False, "count": None}


def check_stuck_sensor(
    train_df: pd.DataFrame,
    date_col: str,
    numeric_cols: list[str],
    min_run_rows: int = 15,
) -> dict[str, Any]:
    """Detect the longest consecutive date-ordered constant reading run."""
    sort_cols = [date_col]
    if "record_id" in train_df.columns:
        sort_cols.append("record_id")
    ordered = train_df.sort_values(sort_cols).reset_index(drop=True)

    best_run: dict[str, Any] | None = None
    best_len = 0

    for col in numeric_cols:
        series = ordered[col]
        run_ids = (series != series.shift()).cumsum()
        grouped = ordered.groupby(run_ids).agg(
            count=(col, "size"),
            start_date=(date_col, "first"),
            end_date=(date_col, "last"),
            n_days=(date_col, "nunique"),
        )
        stuck = grouped[(grouped["count"] >= min_run_rows) & (grouped["n_days"] > 1)]
        if not stuck.empty:
            top = stuck.sort_values("count", ascending=False).iloc[0]
            run_len = int(top["count"])
            if run_len > best_len:
                best_len = run_len
                best_run = {
                    "present": True,
                    "column": col,
                    "start_date": str(top["start_date"]),
                    "end_date": str(top["end_date"]),
                }

    if best_run is not None:
        return best_run
    return {"present": False, "column": None, "start_date": None, "end_date": None}


def check_target_typos(
    train_df: pd.DataFrame,
    target_col: str,
    gap_ratio: float = 2.0,
) -> dict[str, Any]:
    """Detect a cluster of 10x target outliers separated by a large empty gap."""
    values = np.sort(train_df[target_col].dropna().to_numpy())[::-1]
    max_outliers = max(1, int(0.1 * len(values)))

    for idx in range(min(max_outliers, len(values) - 1)):
        if values[idx + 1] > 0 and (values[idx] / values[idx + 1]) >= gap_ratio:
            return {"present": True, "count": idx + 1}

    return {"present": False, "count": None}


def check_spelling_variants(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    categorical_cols: list[str],
) -> dict[str, Any]:
    """Detect categorical columns with noisy spelling/whitespace variants."""
    for col in categorical_cols:
        train_unique = int(train_df[col].nunique(dropna=True))
        later_unique = int(later_df[col].nunique(dropna=True))
        if train_unique > later_unique:
            return {
                "present": True,
                "column": col,
                "true_levels": later_unique,
            }

    return {"present": False, "column": None, "true_levels": None}


def run_all_checks(params: dict[str, Any]) -> dict[str, Any]:
    """Run all seven data quality checks using paths and settings from params.yaml."""
    data_cfg = params["data"]
    schema_cfg = params["schema"]
    checks_cfg = params["checks"]

    train_path = Path(data_cfg["raw_train_path"])
    train_df = pd.read_csv(train_path)
    later_df = pd.read_csv(data_cfg["raw_later_path"])
    holdout_df = pd.read_csv(data_cfg["holdout_path"])

    numeric_cols = list(schema_cfg["numeric_columns"])
    target_col = schema_cfg["target_col"]
    date_col = schema_cfg["date_col"]

    return {
        "train_sha256": compute_file_sha256(train_path),
        "rows_train": int(len(train_df)),
        "rows_later": int(len(later_df)),
        "rows_holdout": int(len(holdout_df)),
        "data_issues": {
            "leaking_column": check_leaking_column(
                train_df,
                holdout_df,
                target_col=target_col,
                corr_threshold=float(checks_cfg["leaking_corr_threshold"]),
            ),
            "unit_mixup": check_unit_mixup(
                train_df,
                group_col=checks_cfg["group_col"],
                numeric_cols=numeric_cols,
                factors=checks_cfg["unit_mixup_factors"],
            ),
            "sentinel_value": check_sentinel_value(
                train_df,
                numeric_cols=numeric_cols,
                candidates=checks_cfg["sentinel_candidates"],
            ),
            "duplicate_rows": check_duplicate_rows(train_df),
            "stuck_sensor": check_stuck_sensor(
                train_df,
                date_col=date_col,
                numeric_cols=numeric_cols,
                min_run_rows=int(checks_cfg["stuck_min_run_rows"]),
            ),
            "target_typos": check_target_typos(
                train_df,
                target_col=target_col,
                gap_ratio=float(checks_cfg["target_typo_gap_ratio"]),
            ),
            "spelling_variants": check_spelling_variants(
                train_df,
                later_df,
                categorical_cols=list(schema_cfg["categorical_columns"]),
            ),
        },
    }


def main() -> None:
    params = load_params()
    report = run_all_checks(params)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
