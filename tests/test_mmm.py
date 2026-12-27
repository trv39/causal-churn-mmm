"""Offline unit tests for MMM preprocessing, leakage prevention, and geo-clustered bootstrap."""

import numpy as np
import pandas as pd

from src.mmm.response_model import (
    PAID_CHANNELS,
    chronological_split,
    fit_mmm_response_model,
    geometric_adstock_by_geo,
    hill_saturation,
    prepare_mmm_dataframe,
)


def _make_synthetic_geo_panel(n_geos: int = 4, n_weeks: int = 30, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n_weeks, freq="W-MON")
    rows = []
    for g in range(n_geos):
        pop = 100_000.0 + g * 25_000.0
        for t_idx, dt in enumerate(dates):
            spends = rng.uniform(500.0, 5000.0, size=len(PAID_CHANNELS))
            comp = rng.normal(0.0, 1.0)
            sent = rng.normal(0.0, 1.0)
            promo = float(rng.random() < 0.2)
            org = int(rng.integers(50_000, 150_000))
            rev_pc = (
                0.35
                + 0.08 * (spends[0] / pop) / (0.02 + spends[0] / pop)
                + 0.05 * (spends[1] / pop) / (0.02 + spends[1] / pop)
                + 0.03 * (spends[2] / pop) / (0.02 + spends[2] / pop)
                + 0.02 * (spends[3] / pop) / (0.02 + spends[3] / pop)
                + 0.06 * (spends[4] / pop) / (0.02 + spends[4] / pop)
                + 0.01 * promo
                - 0.005 * comp
                + 0.005 * sent
                + rng.normal(0.0, 0.002)
            )
            rev_per_conv = 0.02
            conversions = max(1.0, (rev_pc * pop) / rev_per_conv)
            row = {
                "Unnamed: 0": g * n_weeks + t_idx,
                "geo": f"Geo{g}",
                "time": dt.strftime("%Y-%m-%d"),
                "population": pop,
                "conversions": conversions,
                "revenue_per_conversion": rev_per_conv,
                "Organic_channel0_impression": org,
                "competitor_sales_control": comp,
                "sentiment_score_control": sent,
                "Promo": promo,
            }
            for idx, ch in enumerate(PAID_CHANNELS):
                row[ch] = float(spends[idx])
                row[ch.replace("_spend", "_impression")] = int(spends[idx] * 100)
            rows.append(row)
    return pd.DataFrame(rows)


def test_prepare_deduplicates_and_chronological_split_has_no_leakage() -> None:
    df = _make_synthetic_geo_panel(n_geos=3, n_weeks=20)
    df_with_dup = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)

    clean, removed = prepare_mmm_dataframe(df_with_dup)
    assert removed == 2
    assert "Unnamed: 0" not in clean.columns
    assert len(clean) == 60

    train_df, test_df = chronological_split(clean, test_fraction=0.20)
    assert train_df["time"].max() < test_df["time"].min()
    assert len(train_df) + len(test_df) == len(clean)


def test_geometric_adstock_resets_across_geos() -> None:
    df = pd.DataFrame(
        {
            "geo": ["Geo0", "Geo0", "Geo1", "Geo1"],
            "x": [10.0, 0.0, 10.0, 0.0],
        }
    )
    ad = geometric_adstock_by_geo(df, "x", decay=0.5)
    assert np.allclose(ad, [10.0, 5.0, 10.0, 5.0])


def test_hill_saturation_is_bounded_and_monotonic() -> None:
    vals = hill_saturation(np.array([0.0, 10.0, 100.0]), half_sat=10.0)
    assert np.allclose(vals, [0.0, 0.5, 100.0 / 110.0])
    assert vals[0] < vals[1] < vals[2] < 1.0


def test_fit_mmm_response_model_returns_valid_nonnegative_curves_and_bootstrap_se() -> None:
    df = _make_synthetic_geo_panel(n_geos=5, n_weeks=30)
    res = fit_mmm_response_model(
        df,
        test_fraction=0.20,
        decay_grid=(0.0, 0.3),
        k_mult_grid=(1.0,),
        n_bootstrap=20,
        bootstrap_seed=42,
    )
    assert res["metrics"]["test"]["r2"] > 0.70
    assert res["hyperparameters"]["se_method"] == "geo_clustered_bootstrap"
    assert res["hyperparameters"]["n_bootstrap"] == 20
    assert len(res["channels"]) == len(PAID_CHANNELS)
    for ch in res["channels"]:
        assert ch["max_weekly_revenue"] >= 0.0
        assert ch["max_weekly_revenue_se"] >= 0.0
        assert ch["max_weekly_revenue_ols_se"] >= 0.0
        assert ch["max_weekly_revenue_ci95_low"] <= ch["max_weekly_revenue_ci95_high"]
        assert ch["half_sat_weekly_spend"] > 0.0
        assert ch["historical_marginal_roi"] >= 0.0
