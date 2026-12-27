"""Causal churn analysis with explicit DoWhy GML graph, balance diagnostics, and DR uplift."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from dowhy import CausalModel
except ImportError:
    CausalModel = None

TREATMENT_COL = "offer_accepted"
OUTCOME_COL = "churn_binary"

CONFOUNDER_COLS = [
    "MonthsInService",
    "MonthlyRevenue",
    "MonthlyMinutes",
    "PercChangeMinutes",
    "PercChangeRevenues",
    "TotalRecurringCharge",
    "OverageMinutes",
    "CustomerCareCalls",
    "DroppedBlockedCalls",
    "CurrentEquipmentDays",
    "CreditRatingNum",
    "IncomeGroup",
    "ActiveSubs",
    "RetentionCalls",
]


def parse_credit_rating(series: pd.Series) -> pd.Series:
    """Extract numeric rank 1..7 from Cell2Cell CreditRating strings such as '1-Highest'."""
    extracted = series.astype(str).str.extract(r"^(\d+)", expand=False)
    return pd.to_numeric(extracted, errors="coerce")


def build_retention_causal_graph(confounders: list[str] | None = None) -> str:
    """Build an explicit directed acyclic graph (GML) for retention offer acceptance -> churn."""
    conf_list = confounders if confounders is not None else CONFOUNDER_COLS
    lines = ["graph [", "  directed 1"]
    all_nodes = [*conf_list, TREATMENT_COL, OUTCOME_COL]
    for node in all_nodes:
        lines.append(f'  node [ id "{node}" label "{node}" ]')
    for conf in conf_list:
        lines.append(f'  edge [ source "{conf}" target "{TREATMENT_COL}" ]')
        lines.append(f'  edge [ source "{conf}" target "{OUTCOME_COL}" ]')
    lines.append(f'  edge [ source "{TREATMENT_COL}" target "{OUTCOME_COL}" ]')
    lines.append("]")
    gml = "\n".join(lines)
    graph = nx.parse_gml(gml)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Constructed causal graph is not a DAG.")
    return gml


def prepare_retention_cohort(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter to retention-team callers, deduplicate CustomerID, engineer confounders and segments."""
    required = {"CustomerID", "Churn", "MadeCallToRetentionTeam", "RetentionOffersAccepted"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for causal cohort: {sorted(missing)}")

    dedup = df.drop_duplicates().drop_duplicates(subset=["CustomerID"], keep="first").copy()
    dedup[OUTCOME_COL] = dedup["Churn"].astype(str).str.strip().str.lower().isin({"yes", "1", "true"}).astype(int)
    called_mask = dedup["MadeCallToRetentionTeam"].astype(str).str.strip().str.lower().isin({"yes", "1", "true"})

    naive_caller_churn = float(dedup.loc[called_mask, OUTCOME_COL].mean()) if called_mask.any() else 0.0
    naive_noncaller_churn = float(dedup.loc[~called_mask, OUTCOME_COL].mean()) if (~called_mask).any() else 0.0

    cohort = dedup.loc[called_mask].copy().reset_index(drop=True)
    cohort[TREATMENT_COL] = (pd.to_numeric(cohort["RetentionOffersAccepted"], errors="coerce").fillna(0) > 0).astype(int)

    if "CreditRating" in cohort.columns:
        cohort["CreditRatingNum"] = parse_credit_rating(cohort["CreditRating"])
    elif "CreditRatingNum" not in cohort.columns:
        cohort["CreditRatingNum"] = np.nan

    available_confounders = [c for c in CONFOUNDER_COLS if c in cohort.columns]
    for col in available_confounders:
        cohort[col] = pd.to_numeric(cohort[col], errors="coerce")
        med = float(cohort[col].median()) if cohort[col].notna().any() else 0.0
        cohort[col] = cohort[col].fillna(med)

    rev_median = float(cohort["MonthlyRevenue"].median()) if "MonthlyRevenue" in cohort.columns else 0.0
    tenure_median = float(cohort["MonthsInService"].median()) if "MonthsInService" in cohort.columns else 0.0
    rev_label = np.where(cohort["MonthlyRevenue"] >= rev_median, "HighRev", "LowRev")
    tenure_label = np.where(cohort["MonthsInService"] >= tenure_median, "LongTenure", "ShortTenure")
    cohort["segment"] = [f"{r}_{t}" for r, t in zip(rev_label, tenure_label)]

    treated_mask = cohort[TREATMENT_COL] == 1
    naive_treated_churn = float(cohort.loc[treated_mask, OUTCOME_COL].mean()) if treated_mask.any() else 0.0
    naive_control_churn = float(cohort.loc[~treated_mask, OUTCOME_COL].mean()) if (~treated_mask).any() else 0.0

    diagnostics = {
        "full_population_rows": int(len(dedup)),
        "naive_selection_bias_demo": {
            "retention_caller_churn_rate": round(naive_caller_churn, 6),
            "non_caller_churn_rate": round(naive_noncaller_churn, 6),
            "naive_diff_caller_minus_noncaller": round(naive_caller_churn - naive_noncaller_churn, 6),
        },
        "cohort_rows": int(len(cohort)),
        "treated_count": int(treated_mask.sum()),
        "control_count": int((~treated_mask).sum()),
        "treated_rate": round(float(treated_mask.mean()), 6) if len(cohort) > 0 else 0.0,
        "naive_cohort_treated_churn": round(naive_treated_churn, 6),
        "naive_cohort_control_churn": round(naive_control_churn, 6),
        "naive_cohort_diff": round(naive_treated_churn - naive_control_churn, 6),
        "segment_cutoffs": {
            "monthly_revenue_median": round(rev_median, 4),
            "months_in_service_median": round(tenure_median, 4),
        },
        "confounders_used": available_confounders,
    }
    return cohort, diagnostics


def _weighted_mean_var(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0:
        return 0.0, 0.0
    mean = float(np.sum(weights * values) / w_sum)
    var = float(np.sum(weights * ((values - mean) ** 2)) / w_sum)
    return mean, var


def compute_covariate_balance(
    cohort: pd.DataFrame,
    confounders: list[str],
    propensity_scores: np.ndarray,
) -> dict[str, Any]:
    """Compute unweighted vs. stabilized-IPW Standardized Mean Differences (SMDs)."""
    t_vec = cohort[TREATMENT_COL].to_numpy(dtype=int)
    e_hat = np.asarray(propensity_scores, dtype=float)
    p_treat = float(np.mean(t_vec))
    weights = np.where(t_vec == 1, p_treat / e_hat, (1.0 - p_treat) / (1.0 - e_hat))

    t1 = t_vec == 1
    t0 = t_vec == 0
    rows = []
    for col in confounders:
        vals = cohort[col].to_numpy(dtype=float)
        m1_raw, v1_raw = float(np.mean(vals[t1])), float(np.var(vals[t1], ddof=1))
        m0_raw, v0_raw = float(np.mean(vals[t0])), float(np.var(vals[t0], ddof=1))
        pooled_sd_raw = float(np.sqrt(0.5 * (v1_raw + v0_raw)))
        smd_raw = (m1_raw - m0_raw) / pooled_sd_raw if pooled_sd_raw > 1e-12 else 0.0

        m1_w, v1_w = _weighted_mean_var(vals[t1], weights[t1])
        m0_w, v0_w = _weighted_mean_var(vals[t0], weights[t0])
        pooled_sd_w = float(np.sqrt(0.5 * (v1_w + v0_w)))
        smd_w = (m1_w - m0_w) / pooled_sd_w if pooled_sd_w > 1e-12 else 0.0

        rows.append(
            {
                "feature": col,
                "abs_smd_unweighted": round(abs(smd_raw), 4),
                "abs_smd_ipw_weighted": round(abs(smd_w), 4),
            }
        )

    raw_smds = [r["abs_smd_unweighted"] for r in rows]
    w_smds = [r["abs_smd_ipw_weighted"] for r in rows]
    return {
        "max_abs_smd_unweighted": round(float(max(raw_smds)), 4) if raw_smds else 0.0,
        "max_abs_smd_ipw_weighted": round(float(max(w_smds)), 4) if w_smds else 0.0,
        "mean_abs_smd_unweighted": round(float(np.mean(raw_smds)), 4) if raw_smds else 0.0,
        "mean_abs_smd_ipw_weighted": round(float(np.mean(w_smds)), 4) if w_smds else 0.0,
        "n_balanced_below_0_10_unweighted": int(sum(x < 0.10 for x in raw_smds)),
        "n_balanced_below_0_10_ipw_weighted": int(sum(x < 0.10 for x in w_smds)),
        "total_confounders": int(len(rows)),
        "per_feature": rows,
    }


def compute_dr_uplift_qini(
    aipw_scores: np.ndarray,
    uplift_predictions: np.ndarray,
    n_bins: int = 5,
) -> dict[str, Any]:
    """Evaluate out-of-fold DR-Learner targeting via cumulative uplift gain and AUUC vs. random."""
    psi = np.asarray(aipw_scores, dtype=float)
    pred_saved = np.asarray(uplift_predictions, dtype=float)
    n = len(psi)
    if n < n_bins:
        raise ValueError("Sample size must be at least n_bins.")

    order = np.argsort(pred_saved)[::-1]
    ordered_gain = -psi[order]
    cum_gain = np.cumsum(ordered_gain)
    fracs = np.arange(1, n + 1, dtype=float) / float(n)
    total_gain = float(cum_gain[-1])
    random_curve = fracs * total_gain

    auuc_model = float(np.trapezoid(cum_gain, fracs)) if hasattr(np, "trapezoid") else float(np.trapz(cum_gain, fracs))
    auuc_random = float(np.trapezoid(random_curve, fracs)) if hasattr(np, "trapezoid") else float(np.trapz(random_curve, fracs))
    qini_excess = auuc_model - auuc_random

    top40_n = max(1, int(round(0.40 * n)))
    top40_cate = float(np.mean(psi[order[:top40_n]]))
    bot40_cate = float(np.mean(psi[order[-top40_n:]]))

    curve_points = []
    for k in range(1, n_bins + 1):
        cutoff = max(1, int(round((k / n_bins) * n)))
        curve_points.append(
            {
                "target_fraction": round(k / n_bins, 2),
                "customers_targeted": int(cutoff),
                "dr_expected_saved_customers": round(float(cum_gain[cutoff - 1]), 2),
                "random_expected_saved_customers": round(float(random_curve[cutoff - 1]), 2),
            }
        )

    return {
        "auuc_dr_model": round(auuc_model, 4),
        "auuc_random_baseline": round(auuc_random, 4),
        "qini_excess_over_random": round(qini_excess, 4),
        "top_40pct_mean_cate": round(top40_cate, 6),
        "bottom_40pct_mean_cate": round(bot40_cate, 6),
        "uplift_spread_top_vs_bottom_40pct": round(bot40_cate - top40_cate, 6),
        "cumulative_curve": curve_points,
    }


def estimate_aipw_ate_and_segment_cate(
    cohort: pd.DataFrame,
    confounders: list[str],
    n_splits: int = 5,
    seed: int = 42,
    propensity_clip: tuple[float, float] = (0.05, 0.95),
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Estimate cross-fitted AIPW ATE, balance SMDs, overlap trim, DR-Learner Qini, and segment CATE."""
    x_mat = cohort[confounders].to_numpy(dtype=float)
    t_vec = cohort[TREATMENT_COL].to_numpy(dtype=int)
    y_vec = cohort[OUTCOME_COL].to_numpy(dtype=float)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    e_hat = np.zeros(len(cohort), dtype=float)
    mu0_hat = np.zeros(len(cohort), dtype=float)
    mu1_hat = np.zeros(len(cohort), dtype=float)

    for train_idx, val_idx in skf.split(x_mat, t_vec):
        x_tr, t_tr, y_tr = x_mat[train_idx], t_vec[train_idx], y_vec[train_idx]
        x_va = x_mat[val_idx]

        prop_model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, random_state=seed)),
            ]
        )
        prop_model.fit(x_tr, t_tr)
        e_hat[val_idx] = np.clip(prop_model.predict_proba(x_va)[:, 1], propensity_clip[0], propensity_clip[1])

        m0 = HistGradientBoostingRegressor(max_depth=3, max_iter=80, min_samples_leaf=20, random_state=seed)
        m1 = HistGradientBoostingRegressor(max_depth=3, max_iter=80, min_samples_leaf=20, random_state=seed)
        m0.fit(x_tr[t_tr == 0], y_tr[t_tr == 0])
        m1.fit(x_tr[t_tr == 1], y_tr[t_tr == 1])
        mu0_hat[val_idx] = np.clip(m0.predict(x_va), 0.0, 1.0)
        mu1_hat[val_idx] = np.clip(m1.predict(x_va), 0.0, 1.0)

    psi = (
        (mu1_hat - mu0_hat)
        + (t_vec * (y_vec - mu1_hat)) / e_hat
        - ((1 - t_vec) * (y_vec - mu0_hat)) / (1.0 - e_hat)
    )

    oof_uplift_pred = np.zeros(len(cohort), dtype=float)
    skf_stage2 = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + 100)
    for train_idx, val_idx in skf_stage2.split(x_mat, t_vec):
        dr_stage2 = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", RidgeCV(alphas=(10.0, 50.0, 200.0, 1000.0))),
            ]
        )
        dr_stage2.fit(x_mat[train_idx], -psi[train_idx])
        oof_uplift_pred[val_idx] = dr_stage2.predict(x_mat[val_idx])

    ate = float(np.mean(psi))
    se = float(np.std(psi, ddof=1) / np.sqrt(len(psi)))
    ci_low = ate - 1.96 * se
    ci_high = ate + 1.96 * se

    trim_mask = (e_hat >= 0.10) & (e_hat <= 0.90)
    trim_psi = psi[trim_mask]
    trim_ate = float(np.mean(trim_psi)) if len(trim_psi) > 0 else ate
    trim_se = float(np.std(trim_psi, ddof=1) / np.sqrt(len(trim_psi))) if len(trim_psi) > 1 else se

    balance = compute_covariate_balance(cohort, confounders, e_hat)
    qini = compute_dr_uplift_qini(psi, oof_uplift_pred, n_bins=5)

    scored = cohort[["CustomerID", "segment", "MonthlyRevenue", TREATMENT_COL, OUTCOME_COL]].copy()
    scored["propensity_score"] = e_hat
    scored["aipw_score"] = psi
    scored["dr_predicted_churn_reduction"] = oof_uplift_pred

    segment_rows = []
    for seg_name, grp in scored.groupby("segment", sort=True):
        n_seg = int(len(grp))
        seg_cate = float(grp["aipw_score"].mean())
        seg_se = float(grp["aipw_score"].std(ddof=1) / np.sqrt(n_seg)) if n_seg > 1 else 0.0
        mean_rev = float(grp["MonthlyRevenue"].mean())
        baseline_churn = (
            float(grp.loc[grp[TREATMENT_COL] == 0, OUTCOME_COL].mean())
            if (grp[TREATMENT_COL] == 0).any()
            else float(grp[OUTCOME_COL].mean())
        )
        churn_reduction = max(0.0, -seg_cate)
        segment_rows.append(
            {
                "segment": str(seg_name),
                "n_customers": n_seg,
                "treated_rate": round(float(grp[TREATMENT_COL].mean()), 4),
                "control_churn_rate": round(baseline_churn, 4),
                "cate_churn_delta": round(seg_cate, 6),
                "cate_se": round(seg_se, 6),
                "cate_ci_95_low": round(seg_cate - 1.96 * seg_se, 6),
                "cate_ci_95_high": round(seg_cate + 1.96 * seg_se, 6),
                "mean_monthly_revenue": round(mean_rev, 2),
                "expected_6m_saved_rev_per_offer": round(churn_reduction * mean_rev * 6.0, 2),
            }
        )

    segment_df = pd.DataFrame(segment_rows).sort_values("cate_churn_delta").reset_index(drop=True)
    summary = {
        "estimator": "cross_fitted_aipw_doubly_robust",
        "ate_churn_delta": round(ate, 6),
        "se": round(se, 6),
        "ci_95_low": round(ci_low, 6),
        "ci_95_high": round(ci_high, 6),
        "overlap_trimmed_0_10_to_0_90": {
            "rows_kept": int(np.sum(trim_mask)),
            "rows_dropped": int(len(psi) - np.sum(trim_mask)),
            "ate_churn_delta": round(trim_ate, 6),
            "se": round(trim_se, 6),
            "ci_95_low": round(trim_ate - 1.96 * trim_se, 6),
            "ci_95_high": round(trim_ate + 1.96 * trim_se, 6),
        },
        "propensity_overlap": {
            "min": round(float(np.min(e_hat)), 4),
            "p05": round(float(np.percentile(e_hat, 5)), 4),
            "median": round(float(np.median(e_hat)), 4),
            "p95": round(float(np.percentile(e_hat, 95)), 4),
            "max": round(float(np.max(e_hat)), 4),
        },
        "covariate_balance_smd": balance,
        "dr_learner_uplift_qini": qini,
        "segments": segment_df.to_dict(orient="records"),
    }
    return summary, segment_df


def run_dowhy_analysis(
    cohort: pd.DataFrame,
    confounders: list[str],
    num_simulations: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Identify and estimate ATE using DoWhy GML graph and execute refutation and sensitivity checks."""
    if CausalModel is None:
        raise ImportError("dowhy is required to run DoWhy causal estimation and refutations.")

    gml = build_retention_causal_graph(confounders)
    model_df = cohort[[*confounders, TREATMENT_COL, OUTCOME_COL]].copy()
    model_df[TREATMENT_COL] = model_df[TREATMENT_COL].astype(int)
    model_df[OUTCOME_COL] = model_df[OUTCOME_COL].astype(float)

    model = CausalModel(
        data=model_df,
        treatment=TREATMENT_COL,
        outcome=OUTCOME_COL,
        graph=gml,
    )
    identified = model.identify_effect(proceed_when_unidentifiable=True)

    ipw_df = model_df.copy()
    ipw_df[TREATMENT_COL] = ipw_df[TREATMENT_COL].astype(bool)
    ipw_model = CausalModel(
        data=ipw_df,
        treatment=TREATMENT_COL,
        outcome=OUTCOME_COL,
        graph=gml,
    )
    ipw_identified = ipw_model.identify_effect(proceed_when_unidentifiable=True)
    est_ipw = ipw_model.estimate_effect(
        ipw_identified,
        method_name="backdoor.propensity_score_weighting",
        target_units="ate",
        method_params={
            "propensity_score_model": Pipeline(
                [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500, random_state=seed))]
            )
        },
    )
    est_lr = model.estimate_effect(
        identified,
        method_name="backdoor.linear_regression",
        target_units="ate",
    )

    ref_rcc = model.refute_estimate(
        identified,
        est_lr,
        method_name="random_common_cause",
        num_simulations=num_simulations,
        random_seed=seed,
    )
    ref_placebo = model.refute_estimate(
        identified,
        est_lr,
        method_name="placebo_treatment_refuter",
        placebo_type="permute",
        num_simulations=num_simulations,
        random_seed=seed,
    )
    ref_subset = model.refute_estimate(
        identified,
        est_lr,
        method_name="data_subset_refuter",
        subset_fraction=0.80,
        num_simulations=num_simulations,
        random_seed=seed,
    )

    def _pack_refutation(ref: Any) -> dict[str, Any]:
        p_val = None
        if hasattr(ref, "refutation_result") and isinstance(ref.refutation_result, dict):
            raw_p = ref.refutation_result.get("p_value")
            if raw_p is not None:
                p_val = round(float(raw_p), 6)
        new_eff = float(ref.new_effect) if np.isscalar(ref.new_effect) else float(np.mean(ref.new_effect))
        return {
            "estimated_effect": round(float(ref.estimated_effect), 6),
            "new_effect": round(new_eff, 6),
            "p_value": p_val,
        }

    unobserved_sensitivity = []
    for strength in (0.02, 0.05, 0.10):
        ref_u = model.refute_estimate(
            identified,
            est_lr,
            method_name="add_unobserved_common_cause",
            confounders_effect_on_treatment="binary_flip",
            confounders_effect_on_outcome="linear",
            effect_strength_on_treatment=strength,
            effect_strength_on_outcome=strength,
        )
        new_eff = float(ref_u.new_effect) if np.isscalar(ref_u.new_effect) else float(np.mean(ref_u.new_effect))
        unobserved_sensitivity.append(
            {
                "effect_strength": strength,
                "estimated_effect": round(float(ref_u.estimated_effect), 6),
                "new_effect": round(new_eff, 6),
            }
        )

    return {
        "graph_nodes": int(len(confounders) + 2),
        "backdoor_variables_count": int(len(confounders)),
        "estimates": {
            "propensity_score_weighting_ate": round(float(est_ipw.value), 6),
            "linear_regression_ate": round(float(est_lr.value), 6),
        },
        "refutations_on_linear_regression": {
            "random_common_cause": _pack_refutation(ref_rcc),
            "placebo_treatment_permute": _pack_refutation(ref_placebo),
            "data_subset_80pct": _pack_refutation(ref_subset),
        },
        "unobserved_confounder_sensitivity": unobserved_sensitivity,
    }


def run_causal_churn_pipeline(
    df: pd.DataFrame,
    output_dir: str | Path | None = None,
    num_simulations: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full causal churn pipeline (cohort prep, DoWhy + refutations, cross-fitted AIPW CATE)."""
    cohort, diagnostics = prepare_retention_cohort(df)
    confounders = diagnostics["confounders_used"]

    dowhy_report = run_dowhy_analysis(
        cohort,
        confounders=confounders,
        num_simulations=num_simulations,
        seed=seed,
    )
    aipw_summary, segment_df = estimate_aipw_ate_and_segment_cate(
        cohort,
        confounders=confounders,
        n_splits=5,
        seed=seed,
    )

    result = {
        "cohort_diagnostics": diagnostics,
        "dowhy": dowhy_report,
        "aipw_doubly_robust": aipw_summary,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "causal_churn_effects.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        segment_df.to_parquet(out / "segment_cate_summary.parquet", index=False)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DoWhy + AIPW causal churn analysis on Cell2Cell.")
    parser.add_argument("--csv-path", type=Path, required=True, help="Path to cell2celltrain.csv.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/causal"),
        help="Directory for portable JSON and Parquet outputs.",
    )
    parser.add_argument("--num-simulations", type=int, default=30, help="DoWhy refutation simulations.")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path, low_memory=False)
    report = run_causal_churn_pipeline(df, output_dir=args.output_dir, num_simulations=args.num_simulations)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
