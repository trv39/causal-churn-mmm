"""Geo-level Marketing Mix Response Model with adstock, Hill saturation, and geo-clustered bootstrap."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

PAID_CHANNELS = [
    "Channel0_spend",
    "Channel1_spend",
    "Channel2_spend",
    "Channel3_spend",
    "Channel4_spend",
]

CONTROL_COLUMNS = [
    "competitor_sales_control",
    "sentiment_score_control",
    "Promo",
]

REQUIRED_COLUMNS = [
    "geo",
    "time",
    "population",
    "conversions",
    "revenue_per_conversion",
    "Organic_channel0_impression",
    *PAID_CHANNELS,
    *CONTROL_COLUMNS,
]


@dataclass
class ChannelCurveParams:
    """Steady-state aggregate weekly response curve R(S) = max_revenue * S / (half_sat_spend + S)."""

    channel: str
    adstock_decay: float
    per_capita_beta: float
    per_capita_beta_se: float
    per_capita_beta_ols_se: float
    per_capita_half_sat: float
    max_weekly_revenue: float
    max_weekly_revenue_se: float
    max_weekly_revenue_ols_se: float
    max_weekly_revenue_ci95_low: float
    max_weekly_revenue_ci95_high: float
    half_sat_weekly_spend: float
    historical_mean_weekly_spend: float
    historical_estimated_roi: float
    historical_marginal_roi: float


def prepare_mmm_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Validate required columns, drop index artifacts, deduplicate (geo, time), and build revenue."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required MMM columns: {missing}")

    clean = df.copy()
    if "Unnamed: 0" in clean.columns:
        clean = clean.drop(columns=["Unnamed: 0"])

    clean["time"] = pd.to_datetime(clean["time"])
    before = len(clean)
    clean = clean.drop_duplicates(subset=["geo", "time"], keep="last")
    duplicates_removed = int(before - len(clean))

    clean = clean.sort_values(["geo", "time"]).reset_index(drop=True)
    if (clean["population"] <= 0).any():
        raise ValueError("All population values must be strictly positive.")

    clean["revenue"] = clean["conversions"] * clean["revenue_per_conversion"]
    clean["revenue_pc"] = clean["revenue"] / clean["population"]
    clean["organic_pc"] = clean["Organic_channel0_impression"] / clean["population"]
    for ch in PAID_CHANNELS:
        clean[f"{ch}_pc"] = clean[ch] / clean["population"]

    week_of_year = clean["time"].dt.isocalendar().week.astype(float)
    clean["season_sin1"] = np.sin(2.0 * np.pi * week_of_year / 52.0)
    clean["season_cos1"] = np.cos(2.0 * np.pi * week_of_year / 52.0)
    clean["season_sin2"] = np.sin(4.0 * np.pi * week_of_year / 52.0)
    clean["season_cos2"] = np.cos(4.0 * np.pi * week_of_year / 52.0)
    return clean, duplicates_removed


def chronological_split(
    df: pd.DataFrame,
    test_fraction: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split geo-time panel strictly chronologically with zero time or key overlap."""
    if not 0.05 <= test_fraction <= 0.5:
        raise ValueError("test_fraction must be between 0.05 and 0.50.")

    unique_times = np.sort(df["time"].unique())
    if len(unique_times) < 5:
        raise ValueError("Need at least 5 unique time periods for chronological split.")

    split_idx = max(1, int(round(len(unique_times) * (1.0 - test_fraction))))
    split_idx = min(split_idx, len(unique_times) - 1)
    train_times = set(unique_times[:split_idx])
    test_times = set(unique_times[split_idx:])

    train_df = df[df["time"].isin(train_times)].copy().reset_index(drop=True)
    test_df = df[df["time"].isin(test_times)].copy().reset_index(drop=True)

    assert train_df["time"].max() < test_df["time"].min(), "Chronological leakage detected."
    train_keys = set(zip(train_df["geo"], train_df["time"]))
    test_keys = set(zip(test_df["geo"], test_df["time"]))
    assert train_keys.isdisjoint(test_keys), "Overlapping (geo, time) keys in train and test."
    return train_df, test_df


def geometric_adstock_by_geo(
    df: pd.DataFrame,
    column: str,
    decay: float,
) -> np.ndarray:
    """Compute causal geometric adstock a[t] = x[t] + decay * a[t-1] within each geo."""
    if not 0.0 <= decay < 1.0:
        raise ValueError("Adstock decay must be in [0.0, 1.0).")

    out = np.zeros(len(df), dtype=float)
    values = df[column].to_numpy(dtype=float)
    geos = df["geo"].to_numpy()
    for idx in range(len(df)):
        if idx > 0 and geos[idx] == geos[idx - 1]:
            out[idx] = values[idx] + decay * out[idx - 1]
        else:
            out[idx] = values[idx]
    return out


def hill_saturation(x: np.ndarray, half_sat: float) -> np.ndarray:
    """Concave Hill saturation (p=1): x / (half_sat + x) for x >= 0."""
    if half_sat <= 0.0:
        raise ValueError("half_sat must be strictly positive.")
    clipped = np.maximum(x, 0.0)
    return clipped / (half_sat + clipped)


def _compute_train_half_sat_scales(
    train_df: pd.DataFrame,
    decays: dict[str, float],
    k_mults: dict[str, float],
) -> dict[str, float]:
    scales: dict[str, float] = {}
    for ch in PAID_CHANNELS:
        adstocked = geometric_adstock_by_geo(train_df, f"{ch}_pc", decays[ch])
        pos = adstocked[adstocked > 0.0]
        base = float(np.median(pos)) if len(pos) > 0 else 1e-6
        scales[ch] = max(base * k_mults[ch], 1e-8)
    return scales


def _build_design_matrix(
    df: pd.DataFrame,
    decays: dict[str, float],
    half_sats: dict[str, float],
    geo_levels: list[str],
    control_stats: dict[str, tuple[float, float]],
) -> tuple[np.ndarray, list[str]]:
    cols: list[np.ndarray] = []
    names: list[str] = []

    for ch in PAID_CHANNELS:
        ad = geometric_adstock_by_geo(df, f"{ch}_pc", decays[ch])
        sat = hill_saturation(ad, half_sats[ch])
        cols.append(sat)
        names.append(ch)

    scaled_controls = [
        *CONTROL_COLUMNS,
        "organic_pc",
        "season_sin1",
        "season_cos1",
        "season_sin2",
        "season_cos2",
    ]
    for col in scaled_controls:
        mean_val, std_val = control_stats[col]
        cols.append((df[col].to_numpy(dtype=float) - mean_val) / std_val)
        names.append(col)

    cols.append(np.ones(len(df), dtype=float))
    names.append("intercept")

    geo_series = df["geo"].to_numpy()
    for geo in geo_levels[1:]:
        cols.append((geo_series == geo).astype(float))
        names.append(f"geo_{geo}")

    return np.column_stack(cols), names


def _fit_control_stats(train_df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    cols = [
        *CONTROL_COLUMNS,
        "organic_pc",
        "season_sin1",
        "season_cos1",
        "season_sin2",
        "season_cos2",
    ]
    stats: dict[str, tuple[float, float]] = {}
    for col in cols:
        vals = train_df[col].to_numpy(dtype=float)
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals))
        stats[col] = (mean_val, std_val if std_val > 1e-12 else 1.0)
    return stats


def _fit_constrained_ridge(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    n_nonneg: int,
    intercept_idx: int,
    ridge_alpha: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray]:
    n_samples, n_features = x_mat.shape
    penalty_diag = np.full(n_features, np.sqrt(ridge_alpha), dtype=float)
    if 0 <= intercept_idx < n_features:
        penalty_diag[intercept_idx] = 0.0

    x_aug = np.vstack([x_mat, np.diag(penalty_diag)])
    y_aug = np.concatenate([y_vec, np.zeros(n_features, dtype=float)])

    lb = np.full(n_features, -np.inf, dtype=float)
    lb[:n_nonneg] = 0.0
    ub = np.full(n_features, np.inf, dtype=float)

    res = lsq_linear(x_aug, y_aug, bounds=(lb, ub), method="trf")
    coef = res.x

    residuals = y_vec - x_mat @ coef
    dof = max(1, n_samples - n_features)
    sigma2 = float(np.sum(residuals ** 2) / dof)
    xtx_reg = x_mat.T @ x_mat + np.diag(penalty_diag ** 2)
    cov = sigma2 * np.linalg.pinv(xtx_reg)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return coef, se


def geo_clustered_bootstrap_betas(
    x_train: np.ndarray,
    y_train: np.ndarray,
    geos: np.ndarray,
    geo_levels: list[str],
    intercept_idx: int,
    n_channels: int,
    ridge_alpha: float = 1e-2,
    n_bootstrap: int = 100,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample entire geo clusters with replacement to compute cluster-robust beta SEs and 95% CIs."""
    if n_bootstrap < 2:
        raise ValueError("n_bootstrap must be at least 2.")

    n_non_geo = intercept_idx + 1
    n_geos = len(geo_levels)
    geo_slices = [
        (x_train[geos == g, :n_non_geo], y_train[geos == g])
        for g in geo_levels
    ]

    rng = np.random.default_rng(seed)
    boot_betas = np.zeros((n_bootstrap, n_channels), dtype=float)
    for b in range(n_bootstrap):
        sampled_idx = rng.integers(0, n_geos, size=n_geos)
        x_blocks = []
        y_blocks = []
        geo_ids = []
        for pseudo_id, g_idx in enumerate(sampled_idx):
            xb, yb = geo_slices[g_idx]
            x_blocks.append(xb)
            y_blocks.append(yb)
            geo_ids.append(np.full(len(yb), pseudo_id, dtype=int))

        x_base = np.vstack(x_blocks)
        y_boot = np.concatenate(y_blocks)
        g_boot = np.concatenate(geo_ids)

        if n_geos > 1:
            dummies = np.zeros((len(y_boot), n_geos - 1), dtype=float)
            mask = g_boot > 0
            dummies[mask, g_boot[mask] - 1] = 1.0
            x_boot = np.hstack([x_base, dummies])
        else:
            x_boot = x_base

        coef_b, _ = _fit_constrained_ridge(
            x_boot,
            y_boot,
            n_nonneg=n_channels,
            intercept_idx=intercept_idx,
            ridge_alpha=ridge_alpha,
        )
        boot_betas[b] = coef_b[:n_channels]

    boot_se = np.std(boot_betas, axis=0, ddof=1)
    ci_low = np.percentile(boot_betas, 2.5, axis=0)
    ci_high = np.percentile(boot_betas, 97.5, axis=0)
    return boot_se, ci_low, ci_high


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute R2, RMSE, MAE, and MAPE on revenue scale."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    nonzero = np.abs(y_true) > 1e-8
    mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero]))) if np.any(nonzero) else 0.0
    return {
        "r2": round(r2, 6),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mape": round(mape, 6),
    }


def fit_mmm_response_model(
    df: pd.DataFrame,
    test_fraction: float = 0.20,
    ridge_alpha: float = 1e-2,
    decay_grid: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6),
    k_mult_grid: tuple[float, ...] = (0.5, 1.0, 2.0),
    n_bootstrap: int = 100,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Fit leakage-free geo MMM via inner time-series validation and geo-clustered bootstrap SEs."""
    clean, duplicates_removed = prepare_mmm_dataframe(df)
    train_df, test_df = chronological_split(clean, test_fraction=test_fraction)
    inner_train, inner_val = chronological_split(train_df, test_fraction=0.20)

    geo_levels = sorted(train_df["geo"].unique().tolist())
    inner_stats = _fit_control_stats(inner_train)

    decays = {ch: 0.2 for ch in PAID_CHANNELS}
    k_mults = {ch: 1.0 for ch in PAID_CHANNELS}

    def _val_rmse(cand_decays: dict[str, float], cand_k: dict[str, float]) -> float:
        hs = _compute_train_half_sat_scales(inner_train, cand_decays, cand_k)
        x_tr, tr_names = _build_design_matrix(inner_train, cand_decays, hs, geo_levels, inner_stats)
        y_tr = inner_train["revenue_pc"].to_numpy(dtype=float)
        coef, _ = _fit_constrained_ridge(
            x_tr,
            y_tr,
            n_nonneg=len(PAID_CHANNELS),
            intercept_idx=tr_names.index("intercept"),
            ridge_alpha=ridge_alpha,
        )

        full_tr_panel = (
            pd.concat([inner_train, inner_val], ignore_index=True)
            .sort_values(["geo", "time"])
            .reset_index(drop=True)
        )
        x_full, _ = _build_design_matrix(full_tr_panel, cand_decays, hs, geo_levels, inner_stats)
        val_mask = full_tr_panel["time"].isin(set(inner_val["time"])).to_numpy()
        pred_pc = x_full[val_mask] @ coef
        pred_rev = pred_pc * full_tr_panel.loc[val_mask, "population"].to_numpy(dtype=float)
        true_rev = full_tr_panel.loc[val_mask, "revenue"].to_numpy(dtype=float)
        return float(np.sqrt(np.mean((true_rev - pred_rev) ** 2)))

    best_val_rmse = _val_rmse(decays, k_mults)
    for ch in PAID_CHANNELS:
        best_pair = (decays[ch], k_mults[ch])
        for d in decay_grid:
            for km in k_mult_grid:
                cand_d = {**decays, ch: d}
                cand_k = {**k_mults, ch: km}
                score = _val_rmse(cand_d, cand_k)
                if score < best_val_rmse:
                    best_val_rmse = score
                    best_pair = (d, km)
        decays[ch], k_mults[ch] = best_pair

    train_stats = _fit_control_stats(train_df)
    half_sats = _compute_train_half_sat_scales(train_df, decays, k_mults)
    x_train, feature_names = _build_design_matrix(train_df, decays, half_sats, geo_levels, train_stats)
    y_train = train_df["revenue_pc"].to_numpy(dtype=float)
    intercept_idx = feature_names.index("intercept")
    coef, ols_se = _fit_constrained_ridge(
        x_train,
        y_train,
        n_nonneg=len(PAID_CHANNELS),
        intercept_idx=intercept_idx,
        ridge_alpha=ridge_alpha,
    )

    boot_se, boot_ci_low, boot_ci_high = geo_clustered_bootstrap_betas(
        x_train=x_train,
        y_train=y_train,
        geos=train_df["geo"].to_numpy(),
        geo_levels=geo_levels,
        intercept_idx=intercept_idx,
        n_channels=len(PAID_CHANNELS),
        ridge_alpha=ridge_alpha,
        n_bootstrap=n_bootstrap,
        seed=bootstrap_seed,
    )

    x_all, _ = _build_design_matrix(clean, decays, half_sats, geo_levels, train_stats)
    train_mask = clean["time"].isin(set(train_df["time"])).to_numpy()
    test_mask = clean["time"].isin(set(test_df["time"])).to_numpy()

    pred_train_rev = (x_all[train_mask] @ coef) * clean.loc[train_mask, "population"].to_numpy(dtype=float)
    pred_test_rev = (x_all[test_mask] @ coef) * clean.loc[test_mask, "population"].to_numpy(dtype=float)

    train_metrics = evaluate_predictions(clean.loc[train_mask, "revenue"].to_numpy(dtype=float), pred_train_rev)
    test_metrics = evaluate_predictions(clean.loc[test_mask, "revenue"].to_numpy(dtype=float), pred_test_rev)

    geo_pop = train_df.groupby("geo")["population"].mean()
    total_population = float(geo_pop.sum())
    weekly_spend_train = train_df.groupby("time")[PAID_CHANNELS].sum()

    channel_curves: list[dict[str, Any]] = []
    for idx, ch in enumerate(PAID_CHANNELS):
        beta_pc = float(coef[idx])
        beta_boot_se = float(boot_se[idx])
        beta_ols_se = float(ols_se[idx])
        k_pc = float(half_sats[ch])
        decay = float(decays[ch])

        max_rev = total_population * beta_pc
        max_rev_boot_se = total_population * beta_boot_se
        max_rev_ols_se = total_population * beta_ols_se
        max_rev_ci_low = total_population * float(boot_ci_low[idx])
        max_rev_ci_high = total_population * float(boot_ci_high[idx])
        k_agg = k_pc * (1.0 - decay) * total_population
        mean_spend = float(weekly_spend_train[ch].mean())

        est_rev = max_rev * (mean_spend / (k_agg + mean_spend)) if (k_agg + mean_spend) > 0 else 0.0
        est_roi = est_rev / mean_spend if mean_spend > 0 else 0.0
        mroi = (max_rev * k_agg) / ((k_agg + mean_spend) ** 2) if (k_agg + mean_spend) > 0 else 0.0

        curve = ChannelCurveParams(
            channel=ch,
            adstock_decay=round(decay, 4),
            per_capita_beta=round(beta_pc, 6),
            per_capita_beta_se=round(beta_boot_se, 6),
            per_capita_beta_ols_se=round(beta_ols_se, 6),
            per_capita_half_sat=round(k_pc, 8),
            max_weekly_revenue=round(max_rev, 4),
            max_weekly_revenue_se=round(max_rev_boot_se, 4),
            max_weekly_revenue_ols_se=round(max_rev_ols_se, 4),
            max_weekly_revenue_ci95_low=round(max_rev_ci_low, 4),
            max_weekly_revenue_ci95_high=round(max_rev_ci_high, 4),
            half_sat_weekly_spend=round(k_agg, 4),
            historical_mean_weekly_spend=round(mean_spend, 4),
            historical_estimated_roi=round(est_roi, 4),
            historical_marginal_roi=round(mroi, 4),
        )
        channel_curves.append(asdict(curve))

    return {
        "dataset_summary": {
            "rows_after_dedup": int(len(clean)),
            "duplicates_removed": duplicates_removed,
            "geos": int(len(geo_levels)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_start": str(train_df["time"].min().date()),
            "train_end": str(train_df["time"].max().date()),
            "test_start": str(test_df["time"].min().date()),
            "test_end": str(test_df["time"].max().date()),
            "total_population": round(total_population, 2),
            "historical_total_weekly_spend": round(float(weekly_spend_train.sum(axis=1).mean()), 4),
        },
        "hyperparameters": {
            "ridge_alpha": ridge_alpha,
            "inner_val_rmse": round(best_val_rmse, 4),
            "adstock_decays": decays,
            "k_multipliers": k_mults,
            "se_method": "geo_clustered_bootstrap",
            "n_bootstrap": int(n_bootstrap),
            "bootstrap_seed": int(bootstrap_seed),
        },
        "metrics": {
            "train": train_metrics,
            "test": test_metrics,
        },
        "channels": channel_curves,
        "feature_count": int(len(feature_names)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit geo MMM response model and save JSON artifacts.")
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("data/raw/geo_all_channels.csv"),
        help="Path to geo_all_channels.csv.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("artifacts/mmm_response_params.json"),
        help="Path to write portable JSON response parameters.",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=100,
        help="Number of geo-clustered bootstrap replicates for parameter SEs.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path, low_memory=False)
    result = fit_mmm_response_model(df, n_bootstrap=args.n_bootstrap)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("MMM Response Model Summary:")
    print(json.dumps(result["dataset_summary"], indent=2))
    print("Metrics:")
    print(json.dumps(result["metrics"], indent=2))
    print(f"Channel Curves (SE method: {result['hyperparameters']['se_method']}, B={result['hyperparameters']['n_bootstrap']}):")
    for ch in result["channels"]:
        print(
            f"  {ch['channel']} | decay={ch['adstock_decay']} | "
            f"max_rev={ch['max_weekly_revenue']:.2f} | "
            f"boot_SE={ch['max_weekly_revenue_se']:.2f} (OLS_SE={ch['max_weekly_revenue_ols_se']:.2f}) | "
            f"ROI={ch['historical_estimated_roi']:.3f} | mROI={ch['historical_marginal_roi']:.3f}"
        )
    print(f"Saved portable JSON to: {args.output_json}")


if __name__ == "__main__":
    main()
