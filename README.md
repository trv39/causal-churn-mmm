# Causal Churn & Marketing-Mix Budget Optimizer

End-to-end Data, Product, and Economics project combining causal customer retention inference (Cell2Cell Telecom, 51,047 rows) with multi-channel marketing response modeling (Google Meridian geo panel, 6,240 geo-weeks) and open-source CVXPY budget optimization.

## Key Visuals

![Covariate Balance and Segment CATE](artifacts/figures/causal_balance_and_cate.png)

![DR-Learner Qini Curve and Retention Policy Comparison](artifacts/figures/retention_policy_and_qini.png)

![MMM Channel Reallocation and Budget Sweep](artifacts/figures/mmm_reallocation_and_budget_sweep.png)

## Architecture

* `src/data/`: Cached data download (`fetch_data.py`) and schema inspection (`schema.py`) printing column dtypes, null/empty rates, and sample rows before modeling.
* `src/churn/`: Leakage-free pre-intervention churn classifiers (`pipeline.py`: Logistic Regression, MLP Neural Network, LightGBM) with `CustomerID` deduplication, AUC early stopping, Brier calibration tracking, and validation-tuned F1 thresholds.
* `src/causal/`: Explicit DoWhy directed acyclic graph (`causal_churn.py`), backdoor ATE estimation, refutation checks, IPW covariate balance SMDs, overlap trimming, and 5-fold cross-fitted AIPW / DR-Learner Qini uplift evaluation.
* `src/mmm/`: Chronological geo-panel marketing mix model (`response_model.py`) with per-capita geometric adstock, concave Hill saturation, non-negative ridge regression, and 100-replicate geo-clustered block bootstrap uncertainty.
* `src/optimizer/`: Constrained CVXPY optimizers using open-source `CLARABEL` (`budget_optimizer.py`) and `HIGHS` (`retention_allocator.py`) with budget/cost sensitivity sweeps and 1,000-draw Monte Carlo stress tests.
* `src/reporting/`: Headless Matplotlib chart generator (`make_charts.py`) rendering portfolio PNGs directly from verified JSON artifacts.
* `tests/`: Fast, offline, $0 API cost `pytest` suite (`23 passed, 0 warnings`) run via GitHub Actions CI.

## Key Verified Results

* **Churn Prediction (51,047 customers, post-intervention columns excluded):** Calibrated LightGBM (`best_iteration = 209`) achieved `0.6730` test ROC-AUC, `0.4471` PR-AUC, `0.4955` F1, and `0.1893` Brier score, outperforming MLP (`0.6159` ROC-AUC, `0.4653` F1, `0.1991` Brier) and Logistic Regression (`0.6081` ROC-AUC, `0.4633` F1, `0.2416` Brier).
* **Causal Retention Inference (1,745 retention callers):** Unadjusted caller churn was `45.04%` vs. `28.24%` for non-callers (`+16.80 pp` selection bias). Stabilized IPW balanced all `14/14` confounders below `|SMD| < 0.10` (`max |SMD|` reduced from `0.3802` to `0.0491`). DoWhy estimated `-5.74 pp` (linear regression) and `-5.19 pp` (IPW) ATE, passing random common cause (`p = 0.4987`), permuted placebo (`-0.01 pp`, `p = 0.4980`), and 80% subset (`-5.41 pp`, `p = 0.4012`) refutations. Cross-fitted AIPW estimated `-4.14 pp` overall (`-4.72 pp` on 1,719 overlap-trimmed rows), with the strongest lift in `LowRev_ShortTenure` (`-11.05 pp`, 95% CI `[-20.64 pp, -1.46 pp]`). Out-of-fold DR-Learner targeting achieved `44.07` AUUC vs. `36.09` random (`+7.98` Qini excess).
* **Causal Retention Allocation (CVXPY / HIGHS, $15 offer cost, 6-month horizon):** Reallocating offers by segment CATE delivered `$10,111.11` net saved revenue (`1.83x` gross ROI, `69.5` saved customers) on `$12,225.00` spend, outperforming uniform (`-$38.02` net, `1.00x` ROI), churn-risk-only (`$9,101.28` net, `1.70x` ROI), and high-revenue-only (`$5,675.99` net, `1.43x` ROI). In 1,000 Monte Carlo CATE draws, it beat uniform in `82.5%` and churn-risk-only in `97.9%` of scenarios.
* **Geo Marketing Mix & Budget Optimization (6,240 geo-weeks, CVXPY / CLARABEL):** Chronological geo MMM achieved `0.7013` train R2 and `0.6952` test R2 with 100-replicate geo-clustered bootstrap SEs. Constrained reallocation under operational bounds (`25%` to `250%` of historical spend, `45%` max share, `0.50` risk aversion) increased expected weekly revenue by `+$104,388.90` (`+7.17%`) vs. historical spend and `+$55,390.33` (`+3.68%`) vs. uniform spend, beating historical spend in `86.1%` and uniform spend in `73.4%` of 1,000 Monte Carlo draws.

## Quickstart (macOS arm64 / Linux)

```bash
python -m pip install -r requirements.txt
python -m pytest -v
python -m src.data.fetch_data --dataset meridian
python -m src.mmm.response_model
python -m src.optimizer.budget_optimizer
python -m src.optimizer.retention_allocator
python -m src.reporting.make_charts
```

Cloud training modules (`src/churn/pipeline.py`, `src/causal/causal_churn.py`, and `notebooks/kaggle_cell2cell_pipeline.ipynb`) export portable JSON, LightGBM `.txt`, and Parquet artifacts (zero `.pkl` files) so Linux Kaggle runs load cleanly on macOS arm64.

## Honest Limitations

See `METRICS.md` for full verification tables, covariate balance and bootstrap uncertainty diagnostics, and honest methodological limitations.
