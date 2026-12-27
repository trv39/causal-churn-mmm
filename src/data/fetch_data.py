"""Reproducible data download and schema inspection entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

import requests

from src.data.schema import format_schema_report, inspect_csv

MERIDIAN_GEO_URL = (
    "https://raw.githubusercontent.com/google/meridian/refs/heads/main/"
    "meridian/data/simulated_data/csv/geo_all_channels.csv"
)


def download_file(url: str, dest: Path, force: bool = False, timeout: int = 30) -> Path:
    """Download a file to disk unless already cached."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return dest
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    dest.write_bytes(response.content)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download public MMM data (cached) and inspect local CSV schemas."
    )
    parser.add_argument(
        "--dataset",
        choices=["meridian", "local-csv"],
        default="meridian",
        help="Dataset to fetch or inspect.",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=None,
        help="Path to an existing local CSV (used with --dataset local-csv).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory for cached raw files.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("artifacts/schemas"),
        help="Directory for cached JSON schema reports.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if cached on disk.",
    )
    args = parser.parse_args()

    if args.dataset == "meridian":
        csv_path = download_file(
            MERIDIAN_GEO_URL,
            args.data_dir / "geo_all_channels.csv",
            force=args.force,
        )
        report_path = args.report_dir / "meridian_geo_schema.json"
    else:
        if args.csv_path is None:
            raise SystemExit("--csv-path is required when --dataset local-csv is used.")
        csv_path = args.csv_path
        report_path = args.report_dir / f"{csv_path.stem}_schema.json"

    report = inspect_csv(csv_path, output_json=report_path)
    print(format_schema_report(report))
    print(f"Saved schema JSON to: {report_path}")


if __name__ == "__main__":
    main()
