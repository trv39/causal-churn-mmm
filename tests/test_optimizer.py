"""Offline unit tests for CVXPY budget optimizer, constraints, and sensitivity checks."""

import numpy as np
import pytest

from src.optimizer.budget_optimizer import (
    OptimizationConfig,
    compute_spend_bounds,
    evaluate_allocation,
    optimize_channel_budget,
    run_sensitivity_and_stress_tests,
)


def _sample_channels() -> list[dict[str, float | str]]:
    return [
        {
            "channel": "Channel0_spend",
            "max_weekly_revenue": 300_000.0,
            "max_weekly_revenue_se": 15_000.0,
            "half_sat_weekly_spend": 150_000.0,
            "historical_mean_weekly_spend": 250_000.0,
        },
        {
            "channel": "Channel1_spend",
            "max_weekly_revenue": 500_000.0,
            "max_weekly_revenue_se": 20_000.0,
            "half_sat_weekly_spend": 120_000.0,
            "historical_mean_weekly_spend": 200_000.0,
        },
        {
            "channel": "Channel2_spend",
            "max_weekly_revenue": 450_000.0,
            "max_weekly_revenue_se": 18_000.0,
            "half_sat_weekly_spend": 80_000.0,
            "historical_mean_weekly_spend": 70_000.0,
        },
        {
            "channel": "Channel3_spend",
            "max_weekly_revenue": 180_000.0,
            "max_weekly_revenue_se": 12_000.0,
            "half_sat_weekly_spend": 180_000.0,
            "historical_mean_weekly_spend": 550_000.0,
        },
        {
            "channel": "Channel4_spend",
            "max_weekly_revenue": 800_000.0,
            "max_weekly_revenue_se": 25_000.0,
            "half_sat_weekly_spend": 160_000.0,
            "historical_mean_weekly_spend": 300_000.0,
        },
    ]


def test_compute_spend_bounds_rejects_infeasible_budget() -> None:
    hist = np.array([100.0, 200.0, 300.0])
    with pytest.raises(ValueError, match="exceeds total_budget"):
        compute_spend_bounds(
            hist_spend=hist,
            total_budget=100.0,
            min_spend_ratio=0.5,
            max_spend_ratio=2.0,
            max_channel_share=0.5,
        )


def test_evaluate_allocation_handles_zero_spend_and_computes_mroi() -> None:
    res = evaluate_allocation(
        spend=np.array([0.0, 100.0]),
        max_revs=np.array([200.0, 400.0]),
        half_sats=np.array([50.0, 100.0]),
        max_rev_ses=np.array([10.0, 20.0]),
    )
    assert res["total_spend"] == 100.0
    assert res["expected_revenue"] == 200.0
    assert res["channel_roi"][0] == 0.0
    assert res["channel_roi"][1] == 2.0
    assert np.isclose(res["channel_mroi"][1], 1.0)
    assert np.isclose(res["revenue_std"], 10.0)


def test_optimize_channel_budget_beats_baselines_and_respects_constraints() -> None:
    channels = _sample_channels()
    cfg = OptimizationConfig(
        min_spend_ratio=0.25,
        max_spend_ratio=2.50,
        max_channel_share=0.45,
        risk_aversion=0.50,
    )
    res = optimize_channel_budget(channels, cfg)

    total_budget = res["config"]["total_budget"]
    opt = res["allocations"]["optimized"]
    hist = res["allocations"]["historical_scaled"]
    unif = res["allocations"]["uniform"]

    assert opt["total_spend"] <= total_budget + 1e-2
    assert opt["expected_revenue"] >= hist["expected_revenue"]
    assert opt["expected_revenue"] >= unif["expected_revenue"]

    for row in res["channel_plan"]:
        assert row["lower_bound"] - 1e-2 <= row["optimized_spend"] <= row["upper_bound"] + 1e-2
        assert row["optimized_spend"] <= cfg.max_channel_share * total_budget + 1e-2


def test_sensitivity_and_stress_tests_return_monotonic_budget_revenue() -> None:
    channels = _sample_channels()
    out = run_sensitivity_and_stress_tests(
        channels,
        budget_multipliers=(0.8, 1.0, 1.2),
        risk_aversions=(0.0, 1.0),
        n_monte_carlo=200,
        seed=7,
    )
    revs = [r["optimized_revenue"] for r in out["budget_sweep"]]
    assert revs[0] < revs[1] < revs[2]
    assert 0.0 <= out["monte_carlo_stress_test"]["prob_beat_historical"] <= 1.0
