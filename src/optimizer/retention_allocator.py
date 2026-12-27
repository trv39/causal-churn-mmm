"""Causal Retention Offer Budget Allocator using CVXPY (open-source solvers)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cvxpy as cp
import numpy as np


@dataclass
class RetentionBudgetConfig:
    """Parameters for segment-level retention offer allocation."""

    offer_cost: float = 15.0
    horizon_months: float = 6.0
    budget_coverage_fraction: float = 0.50
    total_budget: float | None = None
    max_segment_coverage: float = 1.0
    risk_aversion: float = 0.0


def evaluate_retention_policy(
    coverage: np.ndarray,
    n_customers: np.ndarray,
    cates: np.ndarray,
    cate_ses: np.ndarray,
    monthly_revs: np.ndarray,
    offer_cost: float,
    horizon_months: float,
) -> dict[str, Any]:
    """Evaluate spend, expected saved customers, gross/net saved revenue, ROI, and uncertainty."""
    cov = np.asarray(coverage, dtype=float)
    n_cust = np.asarray(n_customers, dtype=float)
    tau = np.asarray(cates, dtype=float)
    ses = np.asarray(cate_ses, dtype=float)
    revs = np.asarray(monthly_revs, dtype=float)

    offers = n_cust * cov
    spend = offers * offer_cost
    saved_customers = offers * (-tau)
    gross_saved_rev = saved_customers * revs * horizon_months
    net_saved_rev = gross_saved_rev - spend
    gross_rev_std = float(np.sqrt(np.sum((offers * ses * revs * horizon_months) ** 2)))

    total_offers = float(np.sum(offers))
    total_spend = float(np.sum(spend))
    total_saved_cust = float(np.sum(saved_customers))
    total_gross = float(np.sum(gross_saved_rev))
    total_net = float(np.sum(net_saved_rev))
    roi = total_gross / total_spend if total_spend > 0.0 else 0.0

    return {
        "total_offers": round(total_offers, 2),
        "total_spend": round(total_spend, 2),
        "expected_saved_customers": round(total_saved_cust, 2),
        "expected_gross_saved_revenue": round(total_gross, 2),
        "expected_net_saved_revenue": round(total_net, 2),
        "gross_revenue_std": round(gross_rev_std, 2),
        "gross_roi": round(roi, 4),
        "segment_coverage": [round(float(x), 4) for x in cov],
        "segment_offers": [round(float(x), 2) for x in offers],
    }


def _greedy_coverage(n_customers: np.ndarray, priority_scores: np.ndarray, max_offers: float) -> np.ndarray:
    order = np.argsort(priority_scores)[::-1]
    remaining = max(0.0, float(max_offers))
    coverage = np.zeros(len(n_customers), dtype=float)
    for idx in order:
        if remaining <= 0.0 or n_customers[idx] <= 0.0:
            continue
        alloc = min(float(n_customers[idx]), remaining)
        coverage[idx] = alloc / float(n_customers[idx])
        remaining -= alloc
    return coverage


def _installed_lp_solvers() -> list[str]:
    installed = set(cp.installed_solvers())
    candidates = [s for s in ("HIGHS", "CLARABEL", "SCIPY", "SCS") if s in installed]
    if not candidates:
        raise RuntimeError(f"No compatible LP solver found in installed solvers: {sorted(installed)}")
    return candidates


def optimize_retention_budget(
    segments: list[dict[str, Any]],
    config: RetentionBudgetConfig | None = None,
) -> dict[str, Any]:
    """Allocate retention offers across segments via CVXPY vs. uniform, churn-risk, and revenue baselines."""
    cfg = config or RetentionBudgetConfig()
    if len(segments) == 0:
        raise ValueError("segments list cannot be empty.")
    if cfg.offer_cost <= 0.0:
        raise ValueError("offer_cost must be strictly positive.")
    if cfg.horizon_months <= 0.0:
        raise ValueError("horizon_months must be strictly positive.")
    if not 0.0 < cfg.max_segment_coverage <= 1.0:
        raise ValueError("max_segment_coverage must be in (0, 1].")

    names = [str(s["segment"]) for s in segments]
    n_cust = np.array([float(s["n_customers"]) for s in segments], dtype=float)
    cates = np.array([float(s["cate_churn_delta"]) for s in segments], dtype=float)
    cate_ses = np.array([float(s.get("cate_se", 0.0)) for s in segments], dtype=float)
    revs = np.array([float(s["mean_monthly_revenue"]) for s in segments], dtype=float)
    ctrl_churn = np.array([float(s["control_churn_rate"]) for s in segments], dtype=float)

    total_customers = float(np.sum(n_cust))
    total_budget = (
        float(cfg.total_budget)
        if cfg.total_budget is not None
        else total_customers * cfg.budget_coverage_fraction * cfg.offer_cost
    )
    if total_budget <= 0.0:
        raise ValueError("total_budget must be strictly positive.")

    adj_churn_reduction = (-cates) - cfg.risk_aversion * cate_ses
    adj_net_per_offer = adj_churn_reduction * revs * cfg.horizon_months - cfg.offer_cost
    scale = max(float(np.max(np.abs(n_cust * adj_net_per_offer))), 1.0)

    x = cp.Variable(len(segments), nonneg=True)
    objective = cp.Maximize(cp.sum(cp.multiply((n_cust * adj_net_per_offer) / scale, x)))
    constraints = [
        cp.sum(cp.multiply((n_cust * cfg.offer_cost) / total_budget, x)) <= 1.0,
        x <= cfg.max_segment_coverage,
    ]
    problem = cp.Problem(objective, constraints)

    solver_used = "NONE"
    problem_status = "unknown"
    last_err: Exception | None = None
    solved = False
    for candidate in _installed_lp_solvers():
        try:
            problem.solve(solver=candidate)
            if problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} and x.value is not None:
                solver_used = candidate
                problem_status = str(problem.status)
                solved = True
                break
        except cp.error.SolverError as exc:
            last_err = exc

    if not solved or x.value is None:
        raise RuntimeError(
            f"Retention LP failed across solvers; last_status={problem.status}, last_error={last_err}"
        )

    opt_cov = np.clip(np.asarray(x.value, dtype=float), 0.0, cfg.max_segment_coverage)
    max_offers = total_budget / cfg.offer_cost
    unif_cov = np.full(len(segments), min(cfg.max_segment_coverage, max_offers / total_customers), dtype=float)
    risk_cov = _greedy_coverage(n_cust, ctrl_churn, max_offers)
    rev_cov = _greedy_coverage(n_cust, revs, max_offers)

    opt_eval = evaluate_retention_policy(opt_cov, n_cust, cates, cate_ses, revs, cfg.offer_cost, cfg.horizon_months)
    unif_eval = evaluate_retention_policy(unif_cov, n_cust, cates, cate_ses, revs, cfg.offer_cost, cfg.horizon_months)
    risk_eval = evaluate_retention_policy(risk_cov, n_cust, cates, cate_ses, revs, cfg.offer_cost, cfg.horizon_months)
    rev_eval = evaluate_retention_policy(rev_cov, n_cust, cates, cate_ses, revs, cfg.offer_cost, cfg.horizon_months)

    segment_plan = []
    for i, name in enumerate(names):
        gross_per_offer = (-cates[i]) * revs[i] * cfg.horizon_months
        segment_plan.append(
            {
                "segment": name,
                "n_customers": int(n_cust[i]),
                "cate_churn_delta": round(float(cates[i]), 6),
                "cate_se": round(float(cate_ses[i]), 6),
                "control_churn_rate": round(float(ctrl_churn[i]), 4),
                "mean_monthly_revenue": round(float(revs[i]), 2),
                "expected_net_per_offer": round(float(gross_per_offer - cfg.offer_cost), 2),
                "optimized_coverage": round(float(opt_cov[i]), 4),
                "optimized_offers": round(float(opt_cov[i] * n_cust[i]), 2),
            }
        )

    return {
        "solver": solver_used,
        "status": problem_status,
        "config": asdict(
            RetentionBudgetConfig(
                offer_cost=cfg.offer_cost,
                horizon_months=cfg.horizon_months,
                budget_coverage_fraction=cfg.budget_coverage_fraction,
                total_budget=round(total_budget, 2),
                max_segment_coverage=cfg.max_segment_coverage,
                risk_aversion=cfg.risk_aversion,
            )
        ),
        "policies": {
            "causal_optimized": opt_eval,
            "uniform": unif_eval,
            "churn_risk_only": risk_eval,
            "high_revenue_only": rev_eval,
        },
        "uplift": {
            "net_rev_vs_uniform": round(
                opt_eval["expected_net_saved_revenue"] - unif_eval["expected_net_saved_revenue"], 2
            ),
            "net_rev_vs_churn_risk_only": round(
                opt_eval["expected_net_saved_revenue"] - risk_eval["expected_net_saved_revenue"], 2
            ),
            "net_rev_vs_high_revenue_only": round(
                opt_eval["expected_net_saved_revenue"] - rev_eval["expected_net_saved_revenue"], 2
            ),
            "saved_customers_vs_uniform": round(
                opt_eval["expected_saved_customers"] - unif_eval["expected_saved_customers"], 2
            ),
            "saved_customers_vs_churn_risk_only": round(
                opt_eval["expected_saved_customers"] - risk_eval["expected_saved_customers"], 2
            ),
        },
        "segment_plan": segment_plan,
    }


def run_retention_stress_tests(
    segments: list[dict[str, Any]],
    base_config: RetentionBudgetConfig | None = None,
    offer_costs: tuple[float, ...] = (10.0, 15.0, 20.0, 25.0),
    n_monte_carlo: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run offer-cost sensitivity sweep and Monte Carlo CATE-uncertainty stress test."""
    cfg = base_config or RetentionBudgetConfig()
    cost_sweep = []
    for cost in offer_costs:
        run_cfg = RetentionBudgetConfig(
            offer_cost=cost,
            horizon_months=cfg.horizon_months,
            budget_coverage_fraction=cfg.budget_coverage_fraction,
            max_segment_coverage=cfg.max_segment_coverage,
            risk_aversion=cfg.risk_aversion,
        )
        res = optimize_retention_budget(segments, run_cfg)
        cost_sweep.append(
            {
                "offer_cost": cost,
                "causal_net_revenue": res["policies"]["causal_optimized"]["expected_net_saved_revenue"],
                "uniform_net_revenue": res["policies"]["uniform"]["expected_net_saved_revenue"],
                "churn_risk_net_revenue": res["policies"]["churn_risk_only"]["expected_net_saved_revenue"],
                "causal_roi": res["policies"]["causal_optimized"]["gross_roi"],
                "causal_offers_sent": res["policies"]["causal_optimized"]["total_offers"],
            }
        )

    base_res = optimize_retention_budget(segments, cfg)
    cates = np.array([float(s["cate_churn_delta"]) for s in segments], dtype=float)
    cate_ses = np.array([float(s.get("cate_se", 0.0)) for s in segments], dtype=float)
    revs = np.array([float(s["mean_monthly_revenue"]) for s in segments], dtype=float)

    opt_offers = np.array(base_res["policies"]["causal_optimized"]["segment_offers"], dtype=float)
    unif_offers = np.array(base_res["policies"]["uniform"]["segment_offers"], dtype=float)
    risk_offers = np.array(base_res["policies"]["churn_risk_only"]["segment_offers"], dtype=float)

    rng = np.random.default_rng(seed)
    sampled_cates = rng.normal(loc=cates, scale=cate_ses, size=(n_monte_carlo, len(segments)))
    rev_mult = revs * cfg.horizon_months

    opt_net_draws = ((-sampled_cates) * rev_mult - cfg.offer_cost) @ opt_offers
    unif_net_draws = ((-sampled_cates) * rev_mult - cfg.offer_cost) @ unif_offers
    risk_net_draws = ((-sampled_cates) * rev_mult - cfg.offer_cost) @ risk_offers

    monte_carlo = {
        "n_draws": int(n_monte_carlo),
        "seed": int(seed),
        "prob_positive_net_revenue": round(float(np.mean(opt_net_draws > 0.0)), 4),
        "prob_beat_uniform": round(float(np.mean(opt_net_draws > unif_net_draws)), 4),
        "prob_beat_churn_risk_only": round(float(np.mean(opt_net_draws > risk_net_draws)), 4),
        "p05_causal_net_revenue": round(float(np.percentile(opt_net_draws, 5)), 2),
        "median_causal_net_revenue": round(float(np.percentile(opt_net_draws, 50)), 2),
        "p95_causal_net_revenue": round(float(np.percentile(opt_net_draws, 95)), 2),
    }

    return {
        "offer_cost_sweep": cost_sweep,
        "monte_carlo_cate_stress_test": monte_carlo,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize retention offer budget using causal segment CATEs.")
    parser.add_argument(
        "--causal-json",
        type=Path,
        default=Path("artifacts/causal/causal_churn_effects.json"),
        help="Path to causal_churn_effects.json.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("artifacts/retention_optimization.json"),
        help="Path to write retention optimization JSON.",
    )
    parser.add_argument("--offer-cost", type=float, default=15.0, help="Cost per retention offer ($).")
    parser.add_argument("--horizon-months", type=float, default=6.0, help="Retention revenue horizon (months).")
    parser.add_argument(
        "--budget-coverage",
        type=float,
        default=0.50,
        help="Fraction of cohort covered by total retention budget.",
    )
    args = parser.parse_args()

    causal_data = json.loads(args.causal_json.read_text(encoding="utf-8"))
    segments = causal_data["aipw_doubly_robust"]["segments"]
    cfg = RetentionBudgetConfig(
        offer_cost=args.offer_cost,
        horizon_months=args.horizon_months,
        budget_coverage_fraction=args.budget_coverage,
    )

    base_res = optimize_retention_budget(segments, cfg)
    stress = run_retention_stress_tests(segments, base_config=cfg)
    payload = {"base_optimization": base_res, "stress_tests": stress}

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Solver: {base_res['solver']} | Status: {base_res['status']}")
    print("Policy Comparison:")
    for name, pol in base_res["policies"].items():
        print(
            f"  {name:18s} | spend=${pol['total_spend']:8.2f} | "
            f"saved_cust={pol['expected_saved_customers']:5.1f} | "
            f"net=${pol['expected_net_saved_revenue']:9.2f} | ROI={pol['gross_roi']:.2f}x"
        )
    print("Monte Carlo CATE Stress Test:")
    print(json.dumps(stress["monte_carlo_cate_stress_test"], indent=2))
    print(f"Saved retention optimization JSON to: {args.output_json}")


if __name__ == "__main__":
    main()
