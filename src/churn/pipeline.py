"""Leakage-free churn preprocessing and baseline classifier pipeline (Cell2Cell)."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

ID_COLUMN = "CustomerID"
TARGET_COLUMN = "Churn"
POST_INTERVENTION_COLUMNS = [
    "RetentionCalls",
    "RetentionOffersAccepted",
    "MadeCallToRetentionTeam",
]
HIGH_CARDINALITY_COLUMN = "ServiceArea"


def prepare_churn_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Validate target/ID columns, deduplicate CustomerID, and parse numeric strings cleanly."""
    required = {ID_COLUMN, TARGET_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    clean = df.copy()
    before_exact = len(clean)
    clean = clean.drop_duplicates()
    exact_dups = int(before_exact - len(clean))

    before_id = len(clean)
    clean = clean.drop_duplicates(subset=[ID_COLUMN], keep="first")
    id_dups = int(before_id - len(clean))

    target_str = clean[TARGET_COLUMN].astype(str).str.strip().str.lower()
    valid_mask = target_str.isin({"yes", "no", "1", "0", "true", "false"})
    clean = clean.loc[valid_mask].copy().reset_index(drop=True)
    clean["churn_binary"] = target_str.loc[valid_mask].isin({"yes", "1", "true"}).astype(int).to_numpy()

    if "HandsetPrice" in clean.columns:
        clean["HandsetPrice"] = pd.to_numeric(clean["HandsetPrice"], errors="coerce")

    stats = {
        "rows_after_dedup": int(len(clean)),
        "exact_duplicates_removed": exact_dups,
        "id_duplicates_removed": id_dups,
        "positive_churn_count": int(clean["churn_binary"].sum()),
    }
    return clean, stats


def split_churn_data(
    clean_df: pd.DataFrame,
    test_size: float = 0.20,
    val_size_of_train: float = 0.20,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/val/test split with strict zero CustomerID overlap checks."""
    train_full, test_df = train_test_split(
        clean_df,
        test_size=test_size,
        stratify=clean_df["churn_binary"],
        random_state=seed,
    )
    train_df, val_df = train_test_split(
        train_full,
        test_size=val_size_of_train,
        stratify=train_full["churn_binary"],
        random_state=seed,
    )

    tr_ids = set(train_df[ID_COLUMN].tolist())
    va_ids = set(val_df[ID_COLUMN].tolist())
    te_ids = set(test_df[ID_COLUMN].tolist())
    assert tr_ids.isdisjoint(va_ids), "CustomerID leakage between train and val."
    assert tr_ids.isdisjoint(te_ids), "CustomerID leakage between train and test."
    assert va_ids.isdisjoint(te_ids), "CustomerID leakage between val and test."
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def select_pre_intervention_features(df: pd.DataFrame) -> list[str]:
    """Return pre-intervention feature names, excluding ID, target, and retention-contact columns."""
    excluded = {
        ID_COLUMN,
        TARGET_COLUMN,
        "churn_binary",
        *POST_INTERVENTION_COLUMNS,
        HIGH_CARDINALITY_COLUMN,
    }
    return [c for c in df.columns if c not in excluded]


def add_train_frequency_feature(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    column: str = HIGH_CARDINALITY_COLUMN,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Frequency-encode a high-cardinality column strictly from training counts."""
    tr = train_df.copy()
    va = val_df.copy()
    te = test_df.copy()
    if column not in tr.columns:
        return tr, va, te

    freqs = tr[column].fillna("MISSING").astype(str).value_counts(normalize=True).to_dict()
    feat_name = f"{column}_train_freq"
    for frame in (tr, va, te):
        frame[feat_name] = frame[column].fillna("MISSING").astype(str).map(freqs).fillna(0.0)
    return tr, va, te


def build_preprocessor(train_x: pd.DataFrame) -> ColumnTransformer:
    """Build leak-free numeric and categorical preprocessing fitted only on training data."""
    num_cols = [c for c in train_x.columns if pd.api.types.is_numeric_dtype(train_x[c])]
    cat_cols = [c for c in train_x.columns if c not in num_cols]

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def tune_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Pick probability threshold maximizing F1 strictly on validation probabilities."""
    thresholds = np.linspace(0.15, 0.75, 61)
    best_thr = 0.50
    best_f1 = -1.0
    for thr in thresholds:
        preds = (y_prob >= thr).astype(int)
        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return round(best_thr, 4)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, Brier calibration score, and thresholded F1/precision/recall."""
    preds_opt = (y_prob >= threshold).astype(int)
    preds_50 = (y_prob >= 0.50).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 6),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 6),
        "tuned_threshold": round(float(threshold), 4),
        "f1_tuned": round(float(f1_score(y_true, preds_opt, zero_division=0)), 6),
        "precision_tuned": round(float(precision_score(y_true, preds_opt, zero_division=0)), 6),
        "recall_tuned": round(float(recall_score(y_true, preds_opt, zero_division=0)), 6),
        "f1_at_0_50": round(float(f1_score(y_true, preds_50, zero_division=0)), 6),
    }


def run_churn_baselines(
    df: pd.DataFrame,
    output_dir: str | Path | None = None,
    seed: int = 42,
    include_lightgbm: bool = True,
    mlp_max_iter: int = 40,
) -> dict[str, Any]:
    """Train Logistic Regression, MLP Neural Net, and LightGBM baselines with portable exports."""
    clean_df, dedup_stats = prepare_churn_dataframe(df)
    train_df, val_df, test_df = split_churn_data(clean_df, seed=seed)
    train_df, val_df, test_df = add_train_frequency_feature(train_df, val_df, test_df)

    feature_cols = select_pre_intervention_features(train_df)
    for forbidden in POST_INTERVENTION_COLUMNS:
        assert forbidden not in feature_cols, f"Post-intervention column leaked: {forbidden}"

    x_train_raw = train_df[feature_cols]
    x_val_raw = val_df[feature_cols]
    x_test_raw = test_df[feature_cols]
    y_train = train_df["churn_binary"].to_numpy(dtype=int)
    y_val = val_df["churn_binary"].to_numpy(dtype=int)
    y_test = test_df["churn_binary"].to_numpy(dtype=int)

    preprocessor = build_preprocessor(x_train_raw)
    x_train = preprocessor.fit_transform(x_train_raw)
    x_val = preprocessor.transform(x_val_raw)
    x_test = preprocessor.transform(x_test_raw)
    transformed_names = [str(n) for n in preprocessor.get_feature_names_out()]

    models_report: dict[str, Any] = {}
    test_probs_by_model: dict[str, np.ndarray] = {}

    lr = LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        random_state=seed,
    )
    lr.fit(x_train, y_train)
    lr_val_prob = lr.predict_proba(x_val)[:, 1]
    lr_thr = tune_f1_threshold(y_val, lr_val_prob)
    lr_test_prob = lr.predict_proba(x_test)[:, 1]
    models_report["logistic_regression"] = {
        "val": compute_classification_metrics(y_val, lr_val_prob, lr_thr),
        "test": compute_classification_metrics(y_test, lr_test_prob, lr_thr),
    }
    test_probs_by_model["logistic_regression"] = lr_test_prob

    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        alpha=1e-3,
        batch_size=min(256, max(16, len(y_train) // 4)),
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=5,
        max_iter=mlp_max_iter,
        random_state=seed,
    )
    mlp.fit(x_train, y_train)
    mlp_val_prob = mlp.predict_proba(x_val)[:, 1]
    mlp_thr = tune_f1_threshold(y_val, mlp_val_prob)
    mlp_test_prob = mlp.predict_proba(x_test)[:, 1]
    models_report["mlp_neural_net"] = {
        "val": compute_classification_metrics(y_val, mlp_val_prob, mlp_thr),
        "test": compute_classification_metrics(y_test, mlp_test_prob, mlp_thr),
    }
    test_probs_by_model["mlp_neural_net"] = mlp_test_prob

    lgb_booster = None
    top_features: list[dict[str, Any]] = []
    if include_lightgbm and lgb is not None:
        lgb_model = lgb.LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        fit_params = inspect.signature(lgb_model.fit).parameters
        fit_kwargs: dict[str, Any] = {
            "eval_metric": "auc",
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        }
        if "eval_X" in fit_params and "eval_y" in fit_params:
            fit_kwargs["eval_X"] = x_val
            fit_kwargs["eval_y"] = y_val
        else:
            fit_kwargs["eval_set"] = [(x_val, y_val)]

        lgb_model.fit(x_train, y_train, **fit_kwargs)
        lgb_val_prob = lgb_model.predict_proba(x_val)[:, 1]
        lgb_thr = tune_f1_threshold(y_val, lgb_val_prob)
        lgb_test_prob = lgb_model.predict_proba(x_test)[:, 1]
        models_report["lightgbm"] = {
            "best_iteration": int(lgb_model.best_iteration_ or lgb_model.n_estimators),
            "val": compute_classification_metrics(y_val, lgb_val_prob, lgb_thr),
            "test": compute_classification_metrics(y_test, lgb_test_prob, lgb_thr),
        }
        test_probs_by_model["lightgbm"] = lgb_test_prob
        lgb_booster = lgb_model.booster_

        gains = lgb_booster.feature_importance(importance_type="gain")
        order = np.argsort(gains)[::-1][:15]
        top_features = [
            {"feature": transformed_names[i], "gain": round(float(gains[i]), 2)}
            for i in order
        ]

    best_model_name = max(
        models_report.keys(),
        key=lambda m: models_report[m]["test"]["roc_auc"],
    )

    result = {
        "dataset_summary": {
            **dedup_stats,
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "churn_rate_overall": round(float(clean_df["churn_binary"].mean()), 6),
            "raw_feature_count": int(len(feature_cols)),
            "encoded_feature_count": int(len(transformed_names)),
            "excluded_post_intervention_columns": POST_INTERVENTION_COLUMNS,
        },
        "models": models_report,
        "best_model_by_test_roc_auc": best_model_name,
        "lightgbm_top_features_by_gain": top_features,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "churn_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        if lgb_booster is not None:
            lgb_booster.save_model(str(out / "churn_lightgbm.txt"))
        pred_frame = pd.DataFrame(
            {
                ID_COLUMN: test_df[ID_COLUMN].to_numpy(),
                "churn_binary": y_test,
                "best_model_prob": test_probs_by_model[best_model_name],
            }
        )
        pred_frame.to_parquet(out / "churn_test_predictions.parquet", index=False)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leakage-free baseline churn classifiers.")
    parser.add_argument("--csv-path", type=Path, required=True, help="Path to cell2celltrain.csv.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/churn"),
        help="Directory for portable JSON, LightGBM txt, and Parquet outputs.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path, low_memory=False)
    report = run_churn_baselines(df, output_dir=args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
