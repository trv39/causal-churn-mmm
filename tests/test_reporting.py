"""Offline unit test verifying portfolio chart generation from JSON artifacts."""

import json
from pathlib import Path

from src.reporting.make_charts import generate_all_charts


def test_generate_all_charts_creates_three_nonempty_pngs(tmp_path: Path) -> None:
    causal_json = tmp_path / "causal.json"
    retention_json = tmp_path / "retention.json"
    mmm_opt_json = tmp_path / "mmm_opt.json"
    fig_dir = tmp_path / "figures"

    causal_json.write_text(
        json.dumps(
            {
                "aipw_doubly_robust": {
                    "covariate_balance_smd": {
                        "per_feature": [
                            {"feature": "MonthsInService", "abs_smd_unweighted": 0.25, "abs_smd_ipw_weighted": 0.03},
                            {"feature": "MonthlyRevenue", "abs_smd_unweighted": 0.15, "abs_smd_ipw_weighted": 0.02},
                        ]
                    },
                    "dr_learner_uplift_qini": {
                        "auuc_dr_model": 44.0,
                        "auuc_random_baseline": 36.0,
                        "cumulative_curve": [
                            {"target_fraction": 0.5, "dr_expected_saved_customers": 45.0, "random_expected_saved_customers": 35.0},
                            {"target_fraction": 1.0, "dr_expected_saved_customers": 70.0, "random_expected_saved_customers": 70.0},
                        ],
                    },
                    "segments": [
                        {"segment": "LowRev_ShortTenure", "cate_churn_delta": -0.11, "cate_ci_95_low": -0.20, "cate_ci_95_high": -0.02},
                        {"segment": "LowRev_LongTenure", "cate_churn_delta": 0.01, "cate_ci_95_low": -0.08, "cate_ci_95_high": 0.10},
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    retention_json.write_text(
        json.dumps(
            {
                "base_optimization": {
                    "policies": {
                        "causal_optimized": {"expected_net_saved_revenue": 10111.0, "gross_roi": 1.83},
                        "churn_risk_only": {"expected_net_saved_revenue": 9101.0, "gross_roi": 1.70},
                        "high_revenue_only": {"expected_net_saved_revenue": 5676.0, "gross_roi": 1.43},
                        "uniform": {"expected_net_saved_revenue": -38.0, "gross_roi": 1.00},
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    mmm_opt_json.write_text(
        json.dumps(
            {
                "base_optimization": {
                    "uplift": {"vs_historical_pct": 7.17},
                    "channel_plan": [
                        {"channel": "Channel0_spend", "historical_spend": 250000.0, "optimized_spend": 210000.0, "spend_delta_pct": -16.0},
                        {"channel": "Channel1_spend", "historical_spend": 200000.0, "optimized_spend": 345000.0, "spend_delta_pct": 72.5},
                    ],
                },
                "sensitivity": {
                    "budget_sweep": [
                        {"budget_multiplier": 0.75, "total_budget": 1000000.0, "optimized_revenue": 1400000.0, "optimized_roi": 1.40},
                        {"budget_multiplier": 1.00, "total_budget": 1350000.0, "optimized_revenue": 1560000.0, "optimized_roi": 1.15},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    paths = generate_all_charts(causal_json, retention_json, mmm_opt_json, fig_dir)
    assert len(paths) == 3
    for p in paths:
        assert p.exists()
        assert p.stat().st_size > 1000
