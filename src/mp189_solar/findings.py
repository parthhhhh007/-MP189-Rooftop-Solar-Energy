"""Utilities to read and update reports/findings.yaml while preserving comments."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

DEFAULT_FINDINGS_PATH = Path("reports/findings.yaml")


def _format_yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".") if "." in f"{value:.6f}" else str(value)
    text = str(value)
    if re.fullmatch(r"[A-Za-z0-9_.\-/]+", text):
        return text
    escaped = text.replace('"', '\\"')
    return f'"{escaped}"'


def _replace_section_key(
    lines: list[str],
    section: str,
    key: str,
    value: Any,
    subsection: str | None = None,
) -> list[str]:
    """Update a scalar value under `section` (and optional `subsection`) preserving comments."""
    in_section = False
    in_subsection = subsection is None
    updated = list(lines)

    for idx, line in enumerate(updated):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        indent = len(line) - len(line.lstrip(" "))
        if indent == 0:
            in_section = stripped.startswith(f"{section}:")
            in_subsection = subsection is None
            continue

        if not in_section:
            continue

        if subsection is not None and indent == 2:
            if stripped.startswith(f"{subsection}:"):
                in_subsection = True
                continue
            in_subsection = False

        if not in_subsection:
            continue

        target_indent = 4 if subsection is not None else 2
        if indent != target_indent:
            continue

        key_pattern = rf"^(\s*(?:{re.escape(key)}|'{re.escape(key)}'|\"{re.escape(key)}\")\s*:\s*)([^#\n]*?)(\s*(?:#.*)?)$"
        match = re.match(key_pattern, line)
        if match:
            prefix, _, suffix = match.groups()
            updated[idx] = f"{prefix}{_format_yaml_scalar(value)}{suffix}"
            return updated

    raise KeyError(f"Could not find key '{key}' under {section}" + (f".{subsection}" if subsection else ""))


def load_findings(findings_path: str | Path = DEFAULT_FINDINGS_PATH) -> dict[str, Any]:
    """Load reports/findings.yaml as a dictionary."""
    with Path(findings_path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {findings_path}")
    return data


def update_findings_tracking(
    tracking_values: dict[str, Any],
    findings_path: str | Path = DEFAULT_FINDINGS_PATH,
) -> dict[str, Any]:
    """Update the `tracking` section in reports/findings.yaml in-place."""
    path = Path(findings_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    for key in ("experiment_name", "best_run_id", "registered_model_name", "champion_version"):
        if key in tracking_values:
            lines = _replace_section_key(lines, "tracking", key, tracking_values[key])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_findings(path)


def update_findings_monitoring(
    monitoring_values: dict[str, Any],
    findings_path: str | Path = DEFAULT_FINDINGS_PATH,
) -> dict[str, Any]:
    """Update the `monitoring` section in reports/findings.yaml in-place."""
    path = Path(findings_path)
    lines = path.read_text(encoding="utf-8").splitlines()

    psi_map = monitoring_values.get("psi", {})
    for feat, val in psi_map.items():
        lines = _replace_section_key(lines, "monitoring", feat, round(float(val), 6), subsection="psi")

    mae_map = monitoring_values.get("mae_by_group", {})
    for grp, val in mae_map.items():
        lines = _replace_section_key(
            lines, "monitoring", str(grp), round(float(val), 6), subsection="mae_by_group"
        )

    for key in ("most_drifted_feature", "worst_served_group", "mae_v1_on_check", "mae_v2_on_check", "decision"):
        if key in monitoring_values:
            val = monitoring_values[key]
            if isinstance(val, float):
                val = round(val, 6)
            lines = _replace_section_key(lines, "monitoring", key, val)

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_findings(path)
