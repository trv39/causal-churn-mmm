"""Offline unit tests for churn preprocessing, leakage checks, and baseline models."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.churn.pipeline import (
    POST_INTERVENTION_COLUMNS,
    prepare_churn_dataframe,
    run_churn_baselines,
    select_pre_intervention_features,
    split_churn_data,
)


def _make_synthetic_cell2cell(n_rows: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = rng.integers(1, 60, size=n_rows)
    rev = rng.uniform(20.0, 120.0, size=n_rows)
    perc_chg = rng.normal(0.0, 40.0, size=n_rows)
    care_calls = rng.poisson(2.0, size=n_rows).astype(float)
    equip_days = rng.integers(30, 900, size=n_rows).astype(float)
    logit = -1.2 - 0.03 * months - 0.015 * perc_chg + 0.25 * care_calls + 0.002 * equip_days
    probs = 1.0 / (1.0 + np.exp(-logit))
    churn = np.where(rng.random(n_rows) < probs, "Yes", "No")

    ret_calls = np.where((churn == "Yes") & (rng.random(n_rows) < 0.25), 1, 0)
    ret_offers = np.where((ret_calls > 0) & (rng.random(n_rows) < 0.5), 1, 0)
    handset_price = np.where(rng.random(n_rows) < 0.2, "Unknown", "30")

    return pd.DataFrame(
        {
            "CustomerID": np.arange(3000001, 3000001 + n_rows),
            "Churn": churn,
            "MonthlyRevenue": rev,
            "MonthsInService": months,
            "PercChangeMinutes": perc_chg,
            "CustomerCareCalls": care_calls,
            "CurrentEquipmentDays": equip_days,
            "HandsetPrice": handset_price,
            "ServiceArea": rng.choice(["SEAPOR503", "NYCNYC212", "LAXLOS310"], size=n_rows),
            "CreditRating": rng.choice(["1-Highest", "2-High", "3-Good"], size=n_rows),
            "PrizmCode": rng.choice(["Suburban", "Town", "Other"], size=n_rows),
            "RetentionCalls": ret_calls,
            "RetentionOffersAccepted": ret_offers,
            "MadeCallToRetentionTeam": np.where(ret_calls > 0, "Yes", "No"),
        }
    )


def test_prepare_and_split_prevent_id_and_post_intervention_leakage() -> None:
    df = _make_synthetic_cell2cell(n_rows=200)
    df_dup = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)

    clean, stats = prepare_churn_dataframe(df_dup)
    assert stats["exact_duplicates_removed"] == 2
    assert len(clean) == 200
    assert pd.api.types.is_numeric_dtype(clean["HandsetPrice"])

    train_df, val_df, test_df = split_churn_data(clean, seed=42)
    assert set(train_df["CustomerID"]).isdisjoint(set(test_df["CustomerID"]))
    assert set(train_df["CustomerID"]).isdisjoint(set(val_df["CustomerID"]))

    feats = select_pre_intervention_features(train_df)
    for col in POST_INTERVENTION_COLUMNS:
        assert col not in feats


def test_run_churn_baselines_produces_portable_outputs(tmp_path: Path) -> None:
    df = _make_synthetic_cell2cell(n_rows=320, seed=7)
    report = run_churn_baselines(df, output_dir=tmp_path, seed=7, mlp_max_iter=20)

    assert (tmp_path / "churn_metrics.json").exists()
    assert (tmp_path / "churn_test_predictions.parquet").exists()
    assert not list(tmp_path.glob("*.pkl"))

    for model_name in ("logistic_regression", "mlp_neural_net", "lightgbm"):
        metrics = report["models"][model_name]["test"]
        assert 0.50 < metrics["roc_auc"] <= 1.0
        assert 0.0 <= metrics["f1_tuned"] <= 1.0
