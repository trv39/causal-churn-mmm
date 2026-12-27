"""Offline unit tests for causal retention offer budget allocator."""

import numpy as np
import pytest

from src.optimizer.retention_allocator import (
    RetentionBudgetConfig,
    evaluate_retention_policy,
    optimize_retention_budget,
    run_retention_stress_tests,
)


def _sample_segments() -> list[dict[str, float | str]]:
    return [
        {
            "segment": "LowRev_ShortTenure",
            "n_customers": 400,
            "control_churn_rate": 0.54,
            "cate_churn_delta": -0.11,
            "cate_se": 0.04,
            "mean_monthly_revenue": 32.0,
        },
        {
            "segment": "HighRev_ShortTenure",
            "n_customers": 400,
            "control_churn_rate": 0.55,
            "cate_churn_delta": -0.06,
            "cate_se": 0.05,
            "mean_monthly_revenue": 95.0,
        },
        {
            "segment": "HighRev_LongTenure",
            "n_customers": 450,
            "control_churn_rate": 0.43,
            "cate_churn_delta": -0.02,
            "cate_se": 0.05,
            "mean_monthly_revenue": 88.0,
        },
        {
            "segment": "LowRev_LongTenure",
            "n_customers": 450,
            "control_churn_rate": 0.46,
            "cate_churn_delta": 0.015,
            "cate_se": 0.04,
            "mean_monthly_revenue": 30.0,
        },
    ]


def test_evaluate_retention_policy_computes_net_and_roi() -> None:
    res = evaluate_retention_policy(
        coverage=np.array([1.0, 0.0]),
        n_customers=np.array([100.0, 100.0]),
        cates=np.array([-0.10, 0.02]),
        cate_ses=np.array([0.02, 0.02]),
        monthly_revs=np.array([50.0, 50.0]),
        offer_cost=15.0,
        horizon_months=6.0,
    )
    assert res["total_offers"] == 100.0
    assert res["total_spend"] == 1500.0
    assert res["expected_saved_customers"] == 10.0
    assert res["expected_gross_saved_revenue"] == 3000.0
    assert res["expected_net_saved_revenue"] == 1500.0
    assert res["gross_roi"] == 2.0


def test_optimize_retention_budget_skips_negative_value_segment() -> None:
    segments = _sample_segments()
    cfg = RetentionBudgetConfig(offer_cost=15.0, horizon_months=6.0, budget_coverage_fraction=0.50)
    res = optimize_retention_budget(segments, cfg)

    opt = res["policies"]["causal_optimized"]
    unif = res["policies"]["uniform"]
    risk = res["policies"]["churn_risk_only"]

    assert opt["total_spend"] <= res["config"]["total_budget"] + 1e-2
    assert opt["expected_net_saved_revenue"] >= unif["expected_net_saved_revenue"]
    assert opt["expected_net_saved_revenue"] >= risk["expected_net_saved_revenue"]

    plan = {row["segment"]: row for row in res["segment_plan"]}
    assert plan["LowRev_LongTenure"]["optimized_coverage"] <= 1e-3


def test_optimize_retention_budget_rejects_nonpositive_cost() -> None:
    with pytest.raises(ValueError, match="offer_cost"):
        optimize_retention_budget(_sample_segments(), RetentionBudgetConfig(offer_cost=0.0))


def test_retention_stress_tests_return_valid_probabilities() -> None:
    out = run_retention_stress_tests(
        _sample_segments(),
        offer_costs=(10.0, 15.0, 20.0),
        n_monte_carlo=200,
        seed=7,
    )
    assert len(out["offer_cost_sweep"]) == 3
    mc = out["monte_carlo_cate_stress_test"]
    assert 0.0 <= mc["prob_beat_uniform"] <= 1.0
    assert 0.0 <= mc["prob_beat_churn_risk_only"] <= 1.0
