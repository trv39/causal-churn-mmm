"""Offline unit tests for Cell2Cell schema and candidate diagnostics."""

from pathlib import Path

import pandas as pd

from src.churn.inspect_cell2cell import find_cell2cell_csv, inspect_cell2cell


def test_find_and_inspect_cell2cell_csv(tmp_path: Path) -> None:
    csv_file = tmp_path / "cell2celltrain.csv"
    out_json = tmp_path / "cell2cell_schema.json"
    pd.DataFrame(
        {
            "CustomerID": [101, 102, 103, 104],
            "Churn": ["No", "Yes", "No", "No"],
            "RetentionCalls": [0, 1, 0, 2],
            "RetentionOffersAccepted": [0, 0, 0, 1],
            "MonthlyRevenue": [50.0, 75.5, None, 40.0],
        }
    ).to_csv(csv_file, index=False)

    found = find_cell2cell_csv([tmp_path])
    assert found == csv_file

    report = inspect_cell2cell(found, output_json=out_json)
    assert out_json.exists()
    assert report["schema"]["rows"] == 4
    assert report["diagnostics"]["churn_candidates"]["Churn"] == {"No": 3, "Yes": 1}
    assert report["diagnostics"]["retention_candidates_nonzero_rate"]["RetentionCalls"]["gt_zero_count"] == 2
