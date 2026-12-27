"""Constrained Marketing-Mix Budget Optimizer using CVXPY (open-source CLARABEL solver)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cvxpy as cp
import numpy as np


@dataclass
class OptimizationConfig:
    """Operational and risk constraints for weekly channel budget allocation."""

    total_budget: float | None = None
    min_spend_ratio: float = 0.25
    max_spend_ratio: float = 2.50
    max_channel_share: float = 0.45
    risk_aversion: float = 0.50


def evaluate_allocation(
    spend: np.ndarray,
    max_revs: np.ndarray,
    half_sats: np.ndarray,
    max_rev_ses: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate expected incremental revenue, ROI, marginal ROI, and uncertainty for a spend vector."""
    spend = np.asarray(spend, dtype=float)
    max_revs = np.asarray(max_revs, dtype=float)
    half_sats = np.asarray(half_sats, dtype=float)

    denom = half_sats + spend
    sat = np.divide(spend, denom, out=np.zeros_like(spend), where=denom > 0.0)
    channel_rev = max_revs * sat
    channel_roi = np.divide(channel_rev, spend, out=np.zeros_like(channel_rev), where=spend > 0.0)
    channel_mroi = np.divide(max_revs * half_sats, denom ** 2, out=np.zeros_like(spend), where=denom > 0.0)

    total_spend = float(np.sum(spend))
    total_rev = float(np.sum(channel_rev))
    overall_roi = total_rev / total_spend if total_spend > 0.0 else 0.0

    rev_std = 0.0
    if max_rev_ses is not None:
        ses = np.asarray(max_rev_ses, dtype=float)
        rev_std = float(np.sqrt(np.sum((ses * sat) ** 2)))

    return {
        "total_spend": round(total_spend, 4),
        "expected_revenue": round(total_rev, 4),
        "revenue_std": round(rev_std, 4),
        "overall_roi": round(overall_roi, 6),
        "channel_spend": [round(float(x), 4) for x in spend],
        "channel_revenue": [round(float(x), 4) for x in channel_rev],
        "channel_roi": [round(float(x), 6) for x in channel_roi],
        "channel_mroi": [round(float(x), 6) for x in channel_mroi],
    }


def compute_spend_bounds(
    hist_spend: np.ndarray,
    total_budget: float,
    min_spend_ratio: float,
    max_spend_ratio: float,
    max_channel_share: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build per-channel lower and upper spend bounds and validate feasibility."""
    if total_budget <= 0.0:
        raise ValueError("total_budget must be strictly positive.")
    if not 0.0 <= min_spend_ratio <= max_spend_ratio:
        raise ValueError("Require 0 <= min_spend_ratio <= max_spend_ratio.")
    if not 0.0 < max_channel_share <= 1.0:
        raise ValueError("max_channel_share must be in (0, 1].")

    hist = np.asarray(hist_spend, dtype=float)
    lower = np.maximum(0.0, min_spend_ratio * hist)
    ratio_upper = np.where(hist > 0.0, max_spend_ratio * hist, total_budget)
    share_upper = np.full_like(hist, max_channel_share * total_budget, dtype=float)
    upper = np.minimum(ratio_upper, share_upper)

    if float(np.sum(lower)) > total_budget + 1e-6:
        raise ValueError("Infeasible budget: sum of channel minimum spend bounds exceeds total_budget.")
    if np.any(lower > upper + 1e-6):
        raise ValueError("Infeasible channel bounds: at least one lower bound exceeds upper bound.")
    return lower, upper


def _installed_conic_solvers() -> list[str]:
    installed = set(cp.installed_solvers())
    candidates = [s for s in ("CLARABEL", "ECOS", "SCS") if s in installed]
    if not candidates:
        raise RuntimeError(f"No compatible conic solver found in installed solvers: {sorted(installed)}")
    return candidates


def optimize_channel_budget(
    channels: list[dict[str, Any]],
    config: OptimizationConfig | None = None,
) -> dict[str, Any]:
    """Solve concave Hill-saturation budget allocation with CVXPY under spend and risk constraints."""
    cfg = config or OptimizationConfig()
    if len(channels) == 0:
        raise ValueError("channels list cannot be empty.")

    names = [str(c["channel"]) for c in channels]
    max_revs = np.array([float(c["max_weekly_revenue"]) for c in channels], dtype=float)
    max_rev_ses = np.array([float(c.get("max_weekly_revenue_se", 0.0)) for c in channels], dtype=float)
    half_sats = np.array([float(c["half_sat_weekly_spend"]) for c in channels], dtype=float)
    hist_spend = np.array([float(c["historical_mean_weekly_spend"]) for c in channels], dtype=float)

    if np.any(half_sats <= 0.0):
        raise ValueError("All half_sat_weekly_spend values must be strictly positive.")
    if np.any(max_revs < 0.0):
        raise ValueError("All max_weekly_revenue values must be non-negative.")

    hist_total = float(np.sum(hist_spend))
    total_budget = float(cfg.total_budget) if cfg.total_budget is not None else hist_total
    n = len(channels)
    scaled_hist_spend = (
        hist_spend * (total_budget / hist_total)
        if hist_total > 0.0
        else np.full(n, total_budget / n, dtype=float)
    )

    lower, upper = compute_spend_bounds(
        hist_spend=scaled_hist_spend,
        total_budget=total_budget,
        min_spend_ratio=cfg.min_spend_ratio,
        max_spend_ratio=cfg.max_spend_ratio,
        max_channel_share=cfg.max_channel_share,
    )

    eff_revs = np.maximum(max_revs - cfg.risk_aversion * max_rev_ses, 0.0)
    rev_scale = float(np.max(eff_revs))
    solver_used = "NONE"
    problem_status = "optimal"

    if rev_scale <= 0.0:
        opt_spend = lower.copy()
    else:
        k_norm = half_sats / total_budget
        lb_norm = lower / total_budget
        ub_norm = upper / total_budget
        w_norm = eff_revs / rev_scale

        u = cp.Variable(n, nonneg=True)
        inv_terms = [
            float(w_norm[i] * k_norm[i]) * cp.inv_pos(float(k_norm[i]) + u[i])
            for i in range(n)
            if w_norm[i] > 0.0
        ]
        problem = cp.Problem(
            cp.Minimize(cp.sum(inv_terms)),
            [cp.sum(u) <= 1.0, u >= lb_norm, u <= ub_norm],
        )

        last_err: Exception | None = None
        solved = False
        for candidate in _installed_conic_solvers():
            try:
                problem.solve(solver=candidate)
                if problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} and u.value is not None:
                    solver_used = candidate
                    problem_status = str(problem.status)
                    solved = True
                    break
            except cp.error.SolverError as exc:
                last_err = exc

        if not solved or u.value is None:
            raise RuntimeError(
                f"Optimization failed across conic solvers; last_status={problem.status}, last_error={last_err}"
            )
        opt_spend = np.clip(np.asarray(u.value, dtype=float) * total_budget, lower, upper)

    uniform_spend = np.full(n, total_budget / n, dtype=float)

    opt_eval = evaluate_allocation(opt_spend, max_revs, half_sats, max_rev_ses)
    hist_eval = evaluate_allocation(scaled_hist_spend, max_revs, half_sats, max_rev_ses)
    unif_eval = evaluate_allocation(uniform_spend, max_revs, half_sats, max_rev_ses)

    uplift_vs_hist = opt_eval["expected_revenue"] - hist_eval["expected_revenue"]
    uplift_vs_hist_pct = (
        (uplift_vs_hist / hist_eval["expected_revenue"]) * 100.0
        if hist_eval["expected_revenue"] > 0.0
        else 0.0
    )
    uplift_vs_unif = opt_eval["expected_revenue"] - unif_eval["expected_revenue"]
    uplift_vs_unif_pct = (
        (uplift_vs_unif / unif_eval["expected_revenue"]) * 100.0
        if unif_eval["expected_revenue"] > 0.0
        else 0.0
    )

    per_channel_table = []
    for i, name in enumerate(names):
        delta = float(opt_spend[i] - scaled_hist_spend[i])
        delta_pct = (delta / scaled_hist_spend[i] * 100.0) if scaled_hist_spend[i] > 0.0 else 0.0
        per_channel_table.append(
            {
                "channel": name,
                "historical_spend": round(float(scaled_hist_spend[i]), 2),
                "optimized_spend": round(float(opt_spend[i]), 2),
                "spend_delta": round(delta, 2),
                "spend_delta_pct": round(delta_pct, 2),
                "lower_bound": round(float(lower[i]), 2),
                "upper_bound": round(float(upper[i]), 2),
                "optimized_roi": opt_eval["channel_roi"][i],
                "optimized_mroi": opt_eval["channel_mroi"][i],
            }
        )

    return {
        "solver": solver_used,
        "status": problem_status,
        "config": asdict(
            OptimizationConfig(
                total_budget=round(total_budget, 4),
                min_spend_ratio=cfg.min_spend_ratio,
                max_spend_ratio=cfg.max_spend_ratio,
                max_channel_share=cfg.max_channel_share,
                risk_aversion=cfg.risk_aversion,
            )
        ),
        "allocations": {
            "optimized": opt_eval,
            "historical_scaled": hist_eval,
            "uniform": unif_eval,
        },
        "uplift": {
            "vs_historical_revenue": round(uplift_vs_hist, 4),
            "vs_historical_pct": round(uplift_vs_hist_pct, 4),
            "vs_uniform_revenue": round(uplift_vs_unif, 4),
            "vs_uniform_pct": round(uplift_vs_unif_pct, 4),
        },
        "channel_plan": per_channel_table,
    }


def run_sensitivity_and_stress_tests(
    channels: list[dict[str, Any]],
    base_config: OptimizationConfig | None = None,
    budget_multipliers: tuple[float, ...] = (0.75, 0.90, 1.00, 1.10, 1.25),
    risk_aversions: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0),
    n_monte_carlo: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run budget sweep, risk-aversion sweep, and Monte Carlo parameter-uncertainty stress test."""
    cfg = base_config or OptimizationConfig()
    hist_total = sum(float(c["historical_mean_weekly_spend"]) for c in channels)
    base_budget = float(cfg.total_budget) if cfg.total_budget is not None else hist_total

    budget_sweep = []
    for mult in budget_multipliers:
        run_cfg = OptimizationConfig(
            total_budget=base_budget * mult,
            min_spend_ratio=cfg.min_spend_ratio,
            max_spend_ratio=cfg.max_spend_ratio,
            max_channel_share=cfg.max_channel_share,
            risk_aversion=cfg.risk_aversion,
        )
        res = optimize_channel_budget(channels, run_cfg)
        budget_sweep.append(
            {
                "budget_multiplier": mult,
                "total_budget": round(base_budget * mult, 2),
                "optimized_revenue": res["allocations"]["optimized"]["expected_revenue"],
                "optimized_roi": res["allocations"]["optimized"]["overall_roi"],
                "uplift_vs_historical_pct": res["uplift"]["vs_historical_pct"],
                "uplift_vs_uniform_pct": res["uplift"]["vs_uniform_pct"],
            }
        )

    risk_sweep = []
    for lam in risk_aversions:
        run_cfg = OptimizationConfig(
            total_budget=base_budget,
            min_spend_ratio=cfg.min_spend_ratio,
            max_spend_ratio=cfg.max_spend_ratio,
            max_channel_share=cfg.max_channel_share,
            risk_aversion=lam,
        )
        res = optimize_channel_budget(channels, run_cfg)
        risk_sweep.append(
            {
                "risk_aversion": lam,
                "expected_revenue": res["allocations"]["optimized"]["expected_revenue"],
                "revenue_std": res["allocations"]["optimized"]["revenue_std"],
                "uplift_vs_historical_pct": res["uplift"]["vs_historical_pct"],
            }
        )

    base_res = optimize_channel_budget(channels, cfg)
    opt_spend = np.array(base_res["allocations"]["optimized"]["channel_spend"], dtype=float)
    hist_spend = np.array(base_res["allocations"]["historical_scaled"]["channel_spend"], dtype=float)
    unif_spend = np.array(base_res["allocations"]["uniform"]["channel_spend"], dtype=float)

    max_revs = np.array([float(c["max_weekly_revenue"]) for c in channels], dtype=float)
    max_rev_ses = np.array([float(c.get("max_weekly_revenue_se", 0.0)) for c in channels], dtype=float)
    half_sats = np.array([float(c["half_sat_weekly_spend"]) for c in channels], dtype=float)

    opt_sat = opt_spend / (half_sats + opt_spend)
    hist_sat = hist_spend / (half_sats + hist_spend)
    unif_sat = unif_spend / (half_sats + unif_spend)

    rng = np.random.default_rng(seed)
    sampled_v = np.maximum(
        rng.normal(loc=max_revs, scale=max_rev_ses, size=(n_monte_carlo, len(channels))),
        0.0,
    )
    opt_rev_draws = sampled_v @ opt_sat
    hist_rev_draws = sampled_v @ hist_sat
    unif_rev_draws = sampled_v @ unif_sat

    diff_vs_hist = opt_rev_draws - hist_rev_draws
    pct_vs_hist = np.where(hist_rev_draws > 0.0, (diff_vs_hist / hist_rev_draws) * 100.0, 0.0)
    diff_vs_unif = opt_rev_draws - unif_rev_draws
    pct_vs_unif = np.where(unif_rev_draws > 0.0, (diff_vs_unif / unif_rev_draws) * 100.0, 0.0)

    monte_carlo = {
        "n_draws": int(n_monte_carlo),
        "seed": int(seed),
        "prob_beat_historical": round(float(np.mean(diff_vs_hist > 0.0)), 4),
        "mean_uplift_vs_historical_pct": round(float(np.mean(pct_vs_hist)), 4),
        "p05_uplift_vs_historical_pct": round(float(np.percentile(pct_vs_hist, 5)), 4),
        "p95_uplift_vs_historical_pct": round(float(np.percentile(pct_vs_hist, 95)), 4),
        "prob_beat_uniform": round(float(np.mean(diff_vs_unif > 0.0)), 4),
        "mean_uplift_vs_uniform_pct": round(float(np.mean(pct_vs_unif)), 4),
        "p05_uplift_vs_uniform_pct": round(float(np.percentile(pct_vs_unif, 5)), 4),
    }

    return {
        "budget_sweep": budget_sweep,
        "risk_sweep": risk_sweep,
        "monte_carlo_stress_test": monte_carlo,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CVXPY marketing budget optimization and sensitivity tests.")
    parser.add_argument(
        "--mmm-json",
        type=Path,
        default=Path("artifacts/mmm_response_params.json"),
        help="Path to MMM response parameters JSON.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("artifacts/budget_optimization.json"),
        help="Path to write optimization and sensitivity results JSON.",
    )
    parser.add_argument(
        "--risk-aversion",
        type=float,
        default=0.50,
        help="Downside uncertainty penalty multiplier on channel standard errors.",
    )
    args = parser.parse_args()

    mmm_data = json.loads(args.mmm_json.read_text(encoding="utf-8"))
    channels = mmm_data["channels"]
    cfg = OptimizationConfig(risk_aversion=args.risk_aversion)

    base_result = optimize_channel_budget(channels, cfg)
    sensitivity = run_sensitivity_and_stress_tests(channels, base_config=cfg)
    payload = {
        "base_optimization": base_result,
        "sensitivity": sensitivity,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Solver: {base_result['solver']} | Status: {base_result['status']}")
    print("Uplift Summary:")
    print(json.dumps(base_result["uplift"], indent=2))
    print("Channel Reallocation Plan:")
    for row in base_result["channel_plan"]:
        print(
            f"  {row['channel']} | hist={row['historical_spend']:.2f} -> "
            f"opt={row['optimized_spend']:.2f} ({row['spend_delta_pct']:+.1f}%) | "
            f"opt_ROI={row['optimized_roi']:.3f} | opt_mROI={row['optimized_mroi']:.3f}"
        )
    print("Monte Carlo Stress Test:")
    print(json.dumps(sensitivity["monte_carlo_stress_test"], indent=2))
    print(f"Saved optimization JSON to: {args.output_json}")


if __name__ == "__main__":
    main()
