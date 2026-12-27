"""Offline unit tests for schema inspection and caching."""

from pathlib import Path

import pandas as pd

from src.data.fetch_data import download_file
from src.data.schema import format_schema_report, inspect_csv, inspect_dataframe


def test_inspect_dataframe_counts_nulls_and_blank_strings() -> None:
    df = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4],
            "segment": ["A", " ", None, "B"],
            "spend": [10.5, None, 20.0, 30.0],
        }
    )
    report = inspect_dataframe(df, source_name="unit_test")
    rates = {c["column"]: c["null_or_empty_rate"] for c in report["columns"]}

    assert report["rows"] == 4
    assert report["columns_count"] == 3
    assert rates["customer_id"] == 0.0
    assert rates["segment"] == 0.5
    assert rates["spend"] == 0.25
    assert report["sample_row"] == {"customer_id": 1, "segment": "A", "spend": 10.5}


def test_inspect_csv_writes_json_report(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    out_json = tmp_path / "schemas" / "sample.json"
    pd.DataFrame({"a": [1, 2], "b": ["x", ""]}).to_csv(csv_path, index=False)

    report = inspect_csv(csv_path, output_json=out_json)
    text = format_schema_report(report)

    assert out_json.exists()
    assert "Source: sample.csv | Rows: 2 | Columns: 2" in text
    assert "b | " in text


def test_download_file_uses_cache_without_network(tmp_path: Path) -> None:
    cached = tmp_path / "already_here.csv"
    cached.write_text("col1\n1\n", encoding="utf-8")

    result = download_file("https://example.invalid/data.csv", cached, force=False)
    assert result == cached
    assert result.read_text(encoding="utf-8") == "col1\n1\n"
