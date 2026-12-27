"""Generate static portfolio PNG charts from verified JSON artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_causal_balance_and_cate(causal_data: dict, output_path: Path) -> Path:
    """Create 2-panel figure: IPW covariate balance Love plot and segment CATE with 95% CIs."""
    aipw = causal_data["aipw_doubly_robust"]
    bal_rows = sorted(
        aipw["covariate_balance_smd"]["per_feature"],
        key=lambda r: r["abs_smd_unweighted"],
    )
    segs = aipw["segments"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    ax0 = axes[0]
    y_pos = np.arange(len(bal_rows))
    ax0.scatter(
        [r["abs_smd_unweighted"] for r in bal_rows],
        y_pos,
        color="#d95f02",
        label="Unweighted",
        s=50,
        zorder=3,
    )
    ax0.scatter(
        [r["abs_smd_ipw_weighted"] for r in bal_rows],
        y_pos,
        color="#1b9e77",
        label="Stabilized IPW",
        s=50,
        zorder=3,
    )
    for i, r in enumerate(bal_rows):
        ax0.plot(
            [r["abs_smd_ipw_weighted"], r["abs_smd_unweighted"]],
            [i, i],
            color="#cccccc",
            linewidth=1.2,
            zorder=2,
        )
    ax0.axvline(0.10, color="#333333", linestyle="--", linewidth=1.2, label="0.10 Balance Threshold")
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels([r["feature"] for r in bal_rows], fontsize=8.5)
    ax0.set_xlabel("Absolute Standardized Mean Difference (|SMD|)")
    ax0.set_title("Covariate Balance Before vs. After IPW")
    ax0.legend(loc="lower right", fontsize=8.5)
    ax0.grid(axis="x", alpha=0.25)

    ax1 = axes[1]
    seg_names = [s["segment"] for s in segs]
    cates_pp = np.array([s["cate_churn_delta"] * 100.0 for s in segs])
    lows_pp = np.array([s["cate_ci_95_low"] * 100.0 for s in segs])
    highs_pp = np.array([s["cate_ci_95_high"] * 100.0 for s in segs])
    err_low = np.maximum(0.0, cates_pp - lows_pp)
    err_high = np.maximum(0.0, highs_pp - cates_pp)
    y_seg = np.arange(len(seg_names))
    colors = ["#1b9e77" if v < 0 else "#d95f02" for v in cates_pp]

    ax1.barh(y_seg, cates_pp, color=colors, alpha=0.85, height=0.55)
    ax1.errorbar(
        cates_pp,
        y_seg,
        xerr=[err_low, err_high],
        fmt="none",
        ecolor="#222222",
        capsize=4,
        linewidth=1.3,
    )
    ax1.axvline(0.0, color="#333333", linestyle="--", linewidth=1.1)
    ax1.set_yticks(y_seg)
    ax1.set_yticklabels(seg_names, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Estimated Churn Change (percentage points, 95% CI)")
    ax1.set_title("Segment CATE: Retention Offer Acceptance")
    ax1.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_retention_qini_and_policies(
    causal_data: dict,
    retention_data: dict,
    output_path: Path,
) -> Path:
    """Create 2-panel figure: DR-Learner Qini uplift curve and CVXPY retention policy comparison."""
    qini = causal_data["aipw_doubly_robust"]["dr_learner_uplift_qini"]
    curve = qini["cumulative_curve"]
    policies = retention_data["base_optimization"]["policies"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    ax0 = axes[0]
    fracs = [0.0] + [p["target_fraction"] * 100.0 for p in curve]
    dr_saved = [0.0] + [p["dr_expected_saved_customers"] for p in curve]
    rand_saved = [0.0] + [p["random_expected_saved_customers"] for p in curve]
    ax0.plot(fracs, dr_saved, marker="o", linewidth=2.2, color="#1f77b4", label=f"DR-Learner (AUUC={qini['auuc_dr_model']:.1f})")
    ax0.plot(fracs, rand_saved, linestyle="--", linewidth=1.6, color="#7f7f7f", label=f"Random (AUUC={qini['auuc_random_baseline']:.1f})")
    ax0.set_xlabel("Cohort Targeted (%)")
    ax0.set_ylabel("Cumulative Expected Saved Customers")
    ax0.set_title("Out-of-Fold DR-Learner Qini Uplift Curve")
    ax0.legend(loc="upper left", fontsize=9)
    ax0.grid(alpha=0.25)

    ax1 = axes[1]
    order = ["causal_optimized", "churn_risk_only", "high_revenue_only", "uniform"]
    labels = ["Causal CVXPY\n(HIGHS)", "Churn-Risk\nOnly", "High-Revenue\nOnly", "Uniform\nAllocation"]
    net_vals = [policies[k]["expected_net_saved_revenue"] for k in order]
    rois = [policies[k]["gross_roi"] for k in order]
    bar_colors = ["#1b9e77", "#386cb0", "#7570b3", "#d95f02"]

    x_pos = np.arange(len(order))
    bars = ax1.bar(x_pos, net_vals, color=bar_colors, width=0.58)
    ax1.axhline(0.0, color="#333333", linewidth=1.0)
    for bar, val, roi in zip(bars, net_vals, rois):
        y_text = val + 350.0 if val >= 0 else val - 900.0
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_text,
            f"${val:,.0f}\n({roi:.2f}x)",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=8.5,
        )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Expected Net Saved Revenue ($)")
    ax1.set_title("Retention Policy Comparison ($15 Offer, 6-Month Horizon)")
    ax1.set_ylim(min(min(net_vals) - 2200.0, -2000.0), max(net_vals) + 2500.0)
    ax1.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_mmm_reallocation_and_sweep(mmm_opt_data: dict, output_path: Path) -> Path:
    """Create 2-panel figure: Historical vs. CVXPY channel spend and budget sensitivity sweep."""
    plan = mmm_opt_data["base_optimization"]["channel_plan"]
    sweep = mmm_opt_data["sensitivity"]["budget_sweep"]
    uplift_pct = mmm_opt_data["base_optimization"]["uplift"]["vs_historical_pct"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    ax0 = axes[0]
    channels = [r["channel"].replace("_spend", "") for r in plan]
    hist_k = [r["historical_spend"] / 1000.0 for r in plan]
    opt_k = [r["optimized_spend"] / 1000.0 for r in plan]
    deltas = [r["spend_delta_pct"] for r in plan]

    x_pos = np.arange(len(channels))
    width = 0.36
    ax0.bar(x_pos - width / 2, hist_k, width=width, color="#9e9ac8", label="Historical Weekly Spend")
    bars_opt = ax0.bar(x_pos + width / 2, opt_k, width=width, color="#1b9e77", label="CVXPY Optimized (CLARABEL)")
    for bar, d_pct in zip(bars_opt, deltas):
        ax0.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 12.0,
            f"{d_pct:+.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax0.set_xticks(x_pos)
    ax0.set_xticklabels(channels, fontsize=9)
    ax0.set_ylabel("Weekly Spend ($ Thousands)")
    ax0.set_title(f"Channel Budget Reallocation (+{uplift_pct:.2f}% Weekly Revenue)")
    ax0.set_ylim(0, max(max(hist_k), max(opt_k)) * 1.18)
    ax0.legend(loc="upper left", fontsize=8.5)
    ax0.grid(axis="y", alpha=0.25)

    ax1 = axes[1]
    budgets_m = [r["total_budget"] / 1e6 for r in sweep]
    revs_m = [r["optimized_revenue"] / 1e6 for r in sweep]
    rois = [r["optimized_roi"] for r in sweep]

    l1 = ax1.plot(budgets_m, revs_m, marker="o", linewidth=2.2, color="#1f77b4", label="Expected Weekly Revenue ($M)")
    ax1.set_xlabel("Total Weekly Budget ($ Millions)")
    ax1.set_ylabel("Expected Incremental Revenue ($M)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    l2 = ax2.plot(budgets_m, rois, marker="s", linestyle="--", linewidth=1.8, color="#d95f02", label="Overall ROI (x)")
    ax2.set_ylabel("Overall Paid Media ROI (x)", color="#d95f02")
    ax2.tick_params(axis="y", labelcolor="#d95f02")

    lines = l1 + l2
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=8.5)
    ax1.set_title("Budget Sensitivity Sweep (0.75x to 1.25x Spend)")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_charts(
    causal_json: Path,
    retention_json: Path,
    mmm_opt_json: Path,
    output_dir: Path,
) -> list[Path]:
    """Read verified JSON artifacts and render all three portfolio PNG figures."""
    causal_data = json.loads(causal_json.read_text(encoding="utf-8"))
    retention_data = json.loads(retention_json.read_text(encoding="utf-8"))
    mmm_opt_data = json.loads(mmm_opt_json.read_text(encoding="utf-8"))

    paths = [
        plot_causal_balance_and_cate(causal_data, output_dir / "causal_balance_and_cate.png"),
        plot_retention_qini_and_policies(causal_data, retention_data, output_dir / "retention_policy_and_qini.png"),
        plot_mmm_reallocation_and_sweep(mmm_opt_data, output_dir / "mmm_reallocation_and_budget_sweep.png"),
    ]
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate static portfolio PNG charts from verified JSONs.")
    parser.add_argument("--causal-json", type=Path, default=Path("artifacts/causal/causal_churn_effects.json"))
    parser.add_argument("--retention-json", type=Path, default=Path("artifacts/retention_optimization.json"))
    parser.add_argument("--mmm-opt-json", type=Path, default=Path("artifacts/budget_optimization.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/figures"))
    args = parser.parse_args()

    out_paths = generate_all_charts(
        causal_json=args.causal_json,
        retention_json=args.retention_json,
        mmm_opt_json=args.mmm_opt_json,
        output_dir=args.output_dir,
    )
    for p in out_paths:
        print(f"Saved chart: {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
