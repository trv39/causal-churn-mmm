"""Schema and target/treatment inspection helper for Cell2Cell churn data (Kaggle/Colab)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.schema import format_schema_report, inspect_dataframe


def find_cell2cell_csv(search_roots: list[Path] | None = None) -> Path:
    """Locate cell2celltrain.csv under Kaggle input directories or local data/raw."""
    roots = search_roots or [Path("/kaggle/input"), Path("data/raw"), Path(".")]
    for root in roots:
        if not root.exists():
            continue
        matches = sorted(root.rglob("*cell2cell*train*.csv"))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        "Could not find cell2celltrain.csv. On Kaggle, attach dataset "
        "'jpacse/datasets-for-churn-telecom'. On Colab, pass --csv-path after downloading."
    )


def summarize_churn_and_candidates(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize duplicate counts, churn target balance, and retention-related columns."""
    id_candidates = [c for c in df.columns if "id" in c.lower()]
    churn_candidates = [c for c in df.columns if "churn" in c.lower()]
    retention_candidates = [
        c for c in df.columns
        if any(tok in c.lower() for tok in ("retention", "offer", "call", "contract", "credit"))
    ]

    summary: dict[str, Any] = {
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "id_candidates": {},
        "churn_candidates": {},
        "retention_candidates_nonzero_rate": {},
    }

    for col in id_candidates:
        summary["id_candidates"][col] = {
            "n_unique": int(df[col].nunique(dropna=True)),
            "n_duplicates": int(df[col].duplicated().sum()),
        }

    for col in churn_candidates:
        vc = df[col].value_counts(dropna=False).to_dict()
        summary["churn_candidates"][col] = {str(k): int(v) for k, v in vc.items()}

    for col in retention_candidates:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            summary["retention_candidates_nonzero_rate"][col] = {
                "dtype": str(s.dtype),
                "min": None if s.dropna().empty else round(float(s.min()), 4),
                "median": None if s.dropna().empty else round(float(s.median()), 4),
                "max": None if s.dropna().empty else round(float(s.max()), 4),
                "gt_zero_count": int((s.fillna(0) > 0).sum()),
                "gt_zero_rate": round(float((s.fillna(0) > 0).mean()), 6),
            }
        else:
            top = s.value_counts(dropna=False).head(5).to_dict()
            summary["retention_candidates_nonzero_rate"][col] = {
                "dtype": str(s.dtype),
                "top_values": {str(k): int(v) for k, v in top.items()},
            }

    return summary


def inspect_cell2cell(csv_path: str | Path, output_json: str | Path | None = None) -> dict[str, Any]:
    """Read Cell2Cell CSV, build schema + target/treatment summary, and optionally save JSON."""
    path = Path(csv_path)
    df = pd.read_csv(path, low_memory=False)
    schema = inspect_dataframe(df, source_name=path.name)
    diagnostics = summarize_churn_and_candidates(df)
    report = {"schema": schema, "diagnostics": diagnostics}

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Cell2Cell churn CSV schema and treatment candidates.")
    parser.add_argument("--csv-path", type=Path, default=None, help="Explicit path to cell2celltrain.csv.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("artifacts/schemas/cell2cell_schema.json"),
        help="Path to write JSON schema report.",
    )
    args = parser.parse_args()

    csv_path = args.csv_path if args.csv_path is not None else find_cell2cell_csv()
    report = inspect_cell2cell(csv_path, output_json=args.output_json)
    print(format_schema_report(report["schema"]))
    print("Diagnostics:")
    print(json.dumps(report["diagnostics"], indent=2))
    print(f"Saved schema JSON to: {args.output_json}")


if __name__ == "__main__":
    main()
