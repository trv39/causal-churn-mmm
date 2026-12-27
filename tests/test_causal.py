"""Offline unit tests for DoWhy causal graph, balance SMDs, DR uplift Qini, and refutations."""

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from src.causal.causal_churn import (
    build_retention_causal_graph,
    estimate_aipw_ate_and_segment_cate,
    prepare_retention_cohort,
    run_causal_churn_pipeline,
)


def _make_synthetic_retention_data(n_callers: int = 500, n_noncallers: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_total = n_callers + n_noncallers
    called = np.array(["Yes"] * n_callers + ["No"] * n_noncallers)

    months = rng.integers(3, 60, size=n_total).astype(float)
    rev = rng.uniform(25.0, 120.0, size=n_total)
    minutes = rng.uniform(50.0, 900.0, size=n_total)
    perc_m = rng.normal(0.0, 40.0, size=n_total)
    perc_r = rng.normal(0.0, 15.0, size=n_total)
    care = rng.poisson(2.0, size=n_total).astype(float)
    drop_blk = rng.poisson(3.0, size=n_total).astype(float)
    equip = rng.uniform(60.0, 800.0, size=n_total)
    credit = [f"{c}-Tier" for c in rng.integers(1, 6, size=n_total)]
    income = rng.integers(1, 9, size=n_total).astype(float)
    active = rng.integers(1, 3, size=n_total).astype(float)

    t_logit = -0.2 + 0.025 * (months - 30.0) + 0.015 * (rev - 70.0) - 0.15 * care
    t_prob = 1.0 / (1.0 + np.exp(-t_logit))
    offers = np.where(called == "Yes", (rng.random(n_total) < t_prob).astype(int), 0)

    true_tau = np.where(months < 30.0, -0.42, 0.04)
    base_logit = np.where(called == "Yes", 0.4, -1.0) - 0.015 * (months - 30.0) + 0.12 * care
    base_p = 1.0 / (1.0 + np.exp(-base_logit))
    y_prob = np.clip(base_p + true_tau * offers, 0.02, 0.98)
    churn = np.where(rng.random(n_total) < y_prob, "Yes", "No")

    return pd.DataFrame(
        {
            "CustomerID": np.arange(1, n_total + 1),
            "Churn": churn,
            "MadeCallToRetentionTeam": called,
            "RetentionCalls": np.where(called == "Yes", rng.choice([1, 2], size=n_total, p=[0.85, 0.15]), 0),
            "RetentionOffersAccepted": offers,
            "MonthsInService": months,
            "MonthlyRevenue": rev,
            "MonthlyMinutes": minutes,
            "PercChangeMinutes": perc_m,
            "PercChangeRevenues": perc_r,
            "TotalRecurringCharge": np.maximum(5.0, rev * 0.85 + rng.normal(0.0, 4.0, size=n_total)),
            "OverageMinutes": rng.uniform(0.0, 50.0, size=n_total),
            "CustomerCareCalls": care,
            "DroppedBlockedCalls": drop_blk,
            "CurrentEquipmentDays": equip,
            "CreditRating": credit,
            "IncomeGroup": income,
            "ActiveSubs": active,
        }
    )


def test_causal_graph_is_valid_dag() -> None:
    gml = build_retention_causal_graph()
    graph = nx.parse_gml(gml)
    assert nx.is_directed_acyclic_graph(graph)
    assert graph.has_edge("offer_accepted", "churn_binary")
    assert graph.has_edge("MonthsInService", "offer_accepted")
    assert graph.has_edge("MonthsInService", "churn_binary")


def test_prepare_cohort_filters_callers_and_shows_selection_bias() -> None:
    df = _make_synthetic_retention_data(n_callers=300, n_noncallers=200, seed=7)
    cohort, diag = prepare_retention_cohort(df)
    assert len(cohort) == 300
    assert diag["naive_selection_bias_demo"]["naive_diff_caller_minus_noncaller"] > 0.0
    assert set(cohort["segment"].unique()).issubset(
        {"HighRev_LongTenure", "HighRev_ShortTenure", "LowRev_LongTenure", "LowRev_ShortTenure"}
    )


def test_aipw_improves_balance_and_positive_qini_on_heterogeneous_uplift() -> None:
    df = _make_synthetic_retention_data(n_callers=900, n_noncallers=100, seed=42)
    cohort, diag = prepare_retention_cohort(df)
    aipw, seg_df = estimate_aipw_ate_and_segment_cate(cohort, diag["confounders_used"], n_splits=4, seed=42)

    assert aipw["ate_churn_delta"] < -0.05
    assert len(seg_df) == 4
    assert 0.0 < aipw["propensity_overlap"]["min"] < aipw["propensity_overlap"]["max"] < 1.0

    bal = aipw["covariate_balance_smd"]
    assert bal["max_abs_smd_ipw_weighted"] < bal["max_abs_smd_unweighted"]

    qini = aipw["dr_learner_uplift_qini"]
    assert qini["qini_excess_over_random"] > 0.0
    assert len(qini["cumulative_curve"]) == 5


def test_full_dowhy_pipeline_and_portable_exports(tmp_path: Path) -> None:
    df = _make_synthetic_retention_data(n_callers=350, n_noncallers=100, seed=42)
    report = run_causal_churn_pipeline(df, output_dir=tmp_path, num_simulations=10, seed=42)

    assert (tmp_path / "causal_churn_effects.json").exists()
    assert (tmp_path / "segment_cate_summary.parquet").exists()
    assert not list(tmp_path.glob("*.pkl"))

    assert report["dowhy"]["estimates"]["linear_regression_ate"] < 0.0
    placebo_new = report["dowhy"]["refutations_on_linear_regression"]["placebo_treatment_permute"]["new_effect"]
    assert abs(placebo_new) < 0.08
    assert len(report["dowhy"]["unobserved_confounder_sensitivity"]) == 3
