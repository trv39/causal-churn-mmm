"""Schema inspection utilities for tabular datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def _empty_rate(series: pd.Series) -> float:
    null_mask = series.isna()
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        str_empty = series.fillna("").astype(str).str.strip().eq("")
        combined = null_mask | str_empty
    else:
        combined = null_mask
    return round(float(combined.mean()), 6) if len(series) > 0 else 0.0


def inspect_dataframe(df: pd.DataFrame, source_name: str) -> dict[str, Any]:
    """Return row count, column dtypes, null/empty rates, and 1 sample row."""
    columns_summary = [
        {
            "column": str(col),
            "dtype": str(df[col].dtype),
            "null_or_empty_rate": _empty_rate(df[col]),
        }
        for col in df.columns
    ]

    sample_row: dict[str, Any] = {}
    if len(df) > 0:
        raw_row = df.iloc[0].to_dict()
        sample_row = {
            str(k): (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
            for k, v in raw_row.items()
        }

    return {
        "source": source_name,
        "rows": int(len(df)),
        "columns_count": int(len(df.columns)),
        "columns": columns_summary,
        "sample_row": sample_row,
    }


def inspect_csv(csv_path: str | Path, output_json: str | Path | None = None) -> dict[str, Any]:
    """Read a CSV file, inspect its schema, and optionally cache the JSON report."""
    path = Path(csv_path)
    df = pd.read_csv(path, low_memory=False)
    report = inspect_dataframe(df, source_name=path.name)
    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def format_schema_report(report: dict[str, Any]) -> str:
    """Format a schema report as concise plain text for terminal inspection."""
    lines = [
        f"Source: {report['source']} | Rows: {report['rows']} | Columns: {report['columns_count']}",
        "Columns (name | dtype | null_or_empty_rate):",
    ]
    for col in report["columns"]:
        lines.append(
            f"  {col['column']} | {col['dtype']} | {col['null_or_empty_rate']:.4%}"
        )
    lines.append("Sample row 0:")
    lines.append(json.dumps(report["sample_row"], indent=2))
    return "\n".join(lines)
