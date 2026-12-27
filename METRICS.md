# Verified Metrics, Sensitivity Tests, and Honest Limitations

All figures below were measured directly from code runs in this repository (local macOS arm64 for Meridian MMM, geo-clustered bootstrap, CVXPY optimization, and chart generation; Kaggle for Cell2Cell 51,047-row churn and causal runs).

## 1. Baseline Churn Classification (Cell2Cell, 51,047 Rows)

* Dataset: `cell2celltrain.csv`, 51,047 deduplicated rows (32,669 train, 8,168 validation, 10,210 test; overall churn rate `28.82%`).
* Leakage prevention: Zero `CustomerID` overlap across splits; excluded post-intervention columns (`RetentionCalls`, `RetentionOffersAccepted`, `MadeCallToRetentionTeam`); frequency-encoded `ServiceArea` on train only; tuned F1 thresholds strictly on validation.
* Logistic Regression (test): ROC-AUC `0.6081`, PR-AUC `0.3674`, Brier `0.2416`, F1 `0.4633` (precision `0.3276`, recall `0.7910`, threshold `0.44`).
* MLP Neural Network (test): ROC-AUC `0.6159`, PR-AUC `0.3799`, Brier `0.1991`, F1 `0.4653` (precision `0.3159`, recall `0.8831`, threshold `0.19`).
* LightGBM (test, best model, AUC early stopping): ROC-AUC `0.6730`, PR-AUC `0.4471`, Brier `0.1893`, F1 `0.4955` (precision `0.3797`, recall `0.7128`, threshold `0.27`, `best_iteration = 209`).
* Top LightGBM features by gain: `CurrentEquipmentDays` (`12,836.07`), `MonthsInService` (`8,869.36`), `MonthlyMinutes` (`7,294.39`), `PercChangeMinutes` (`6,727.12`), `TotalRecurringCharge` (`4,658.33`).

## 2. Causal Retention Analysis (DoWhy + Cross-Fitted AIPW & DR-Learner)

* Selection bias baseline (full 51,047 rows): Retention callers churned at `45.04%` vs. `28.24%` for non-callers (`+16.80 pp`).
* Causal cohort: `1,745` retention-team callers (`881` accepted an offer, `864` did not; unadjusted churn `41.09%` vs. `49.07%`).
* Explicit DAG: 16 nodes (14 pre-call confounders, `offer_accepted`, `churn_binary`) verified acyclic via `networkx`.
* Covariate balance (Standardized Mean Differences across all 14 confounders): Unweighted max `|SMD| = 0.3802` (`mean = 0.1266`, `7/14` below `0.10`) improved after stabilized IPW to max `|SMD| = 0.0491` (`mean = 0.0268`, `14/14` below `0.10`).
* DoWhy Backdoor ATE Estimates: Linear regression `-5.74 pp` (`-0.057377`); Propensity score weighting `-5.19 pp` (`-0.051872`).
* DoWhy Refutations (50 simulations on linear regression):
  * Random common cause: new effect `-0.057376` (`p = 0.4987`).
  * Permuted placebo treatment: new effect `-0.000126` (`p = 0.4980`).
  * 80% data subset: new effect `-0.054118` (`p = 0.4012`).
* Unobserved confounder sensitivity: Effect moved to `-0.0521` at strength `0.02`, attenuated to `-0.0164` at strength `0.05`, and measured `-0.0551` at strength `0.10`.
* Cross-Fitted 5-Fold AIPW ATE: `-4.14 pp` (`SE = 2.72 pp`, 95% CI `[-9.46 pp, +1.19 pp]`; propensity overlap `0.1237` to `0.9500`, median `0.4844`).
* Overlap-trimmed AIPW (`0.10 <= e_hat <= 0.90`, 1,719 rows kept, 26 dropped): ATE `-4.72 pp` (`SE = 2.54 pp`, 95% CI `[-9.71 pp, +0.27 pp]`).
* Out-of-Fold DR-Learner Qini / Uplift Evaluation: AUUC `44.0712` vs. `36.0913` random (`+7.9798` Qini excess); top 40% mean CATE `-4.36 pp` vs. bottom 40% `-0.39 pp`; at 60% targeting, DR saves `69.48` expected customers vs. `43.31` random.
* Segment-Level CATE (split at median revenue `$49.65` and median tenure `21` months):
  * `LowRev_ShortTenure` (`n = 409`): CATE `-11.05 pp` (95% CI `[-20.64 pp, -1.46 pp]`), `$20.63` expected 6-month saved revenue per offer.
  * `HighRev_ShortTenure` (`n = 406`): CATE `-5.97 pp` (95% CI `[-16.16 pp, +4.22 pp]`), `$34.23` expected 6-month saved revenue per offer.
  * `HighRev_LongTenure` (`n = 473`): CATE `-1.95 pp` (95% CI `[-14.39 pp, +10.48 pp]`), `$10.43` expected 6-month saved revenue per offer.
  * `LowRev_LongTenure` (`n = 457`): CATE `+1.42 pp` (95% CI `[-8.19 pp, +11.04 pp]`), `$0.00` expected 6-month saved revenue per offer.

## 3. Causal Retention Offer Allocation (CVXPY / HIGHS)

* Setup: `$15.00` per offer, 6-month horizon, budget sized to 50% cohort coverage (`$13,087.50`).
* Causal-Optimized (CVXPY / HIGHS): Spend `$12,225.00` (skips negative-net segments), `69.5` expected saved customers, `$10,111.11` net saved revenue, `1.83x` gross ROI.
* Uniform Baseline: Spend `$13,087.50`, `36.1` expected saved customers, `-$38.02` net saved revenue, `1.00x` gross ROI (`+$10,149.13` net uplift for causal policy).
* Churn-Risk-Only Baseline: Spend `$13,087.50`, `68.6` expected saved customers, `$9,101.28` net saved revenue, `1.70x` gross ROI (`+$1,009.83` net uplift for causal policy).
* High-Revenue-Only Baseline: Spend `$13,087.50`, `33.4` expected saved customers, `$5,675.99` net saved revenue, `1.43x` gross ROI (`+$4,435.12` net uplift for causal policy).
* Monte Carlo CATE Stress Test (1,000 draws, seed `42`): `78.4%` probability of positive net revenue, `82.5%` probability of beating uniform, `97.9%` probability of beating churn-risk-only; 5th / 50th / 95th percentile net revenue `-$10,261.25` / `$9,940.24` / `$31,766.39`.

## 4. Geo Marketing Mix Model & Channel Optimizer (Meridian, 6,240 Rows)

* Split: 40 geos, chronological train (`2021-01-25` to `2023-06-12`, 5,000 rows) vs. test (`2023-06-19` to `2024-01-15`, 1,240 rows); zero duplicates, zero date overlap.
* Model fit: Train R2 `0.7013` (RMSE `$65,934.81`, MAE `$48,425.40`, MAPE `31.04%`); Test R2 `0.6952` (RMSE `$69,177.61`, MAE `$50,115.30`, MAPE `32.15%`).
* Parameter uncertainty: 100-replicate geo-clustered block bootstrap (seed `42`) capturing within-geo temporal correlation alongside OLS SEs.
* Constrained CVXPY Optimization (`CLARABEL`, weekly budget `$1,367,817.77`, channel bounds `25%` to `250%` of historical, max share `45%`, risk aversion `0.50`):
  * Uplift vs. historical spend: `+$104,388.90` weekly revenue (`+7.17%`).
  * Uplift vs. uniform spend: `+$55,390.33` weekly revenue (`+3.68%`).
  * Reallocation shifts: `Channel3_spend` `-75.0%` and `Channel0_spend` `-15.6%` reallocated into `Channel2_spend` (`+123.6%`), `Channel1_spend` (`+75.5%`), and `Channel4_spend` (`+73.7%`).
* Monte Carlo Stress Test (1,000 draws, seed `42`): `86.1%` probability of beating historical spend (mean uplift `+6.47%`, 5th to 95th percentile `-4.64%` to `+15.44%`); `73.4%` probability of beating uniform spend (mean uplift `+2.81%`, 5th percentile `-6.06%`).

## 5. Honest Limitations

* **Observational causal identification:** Cell2Cell is not a randomized controlled trial. Although stabilized IPW balanced all 14 observed confounders below `|SMD| < 0.10`, accepting a retention offer (`offer_accepted`) can still reflect unobserved intent to stay. Sensitivity testing showed attenuation at moderate unobserved confounding (`0.05` strength), and both the full (`[-9.46 pp, +1.19 pp]`) and overlap-trimmed (`[-9.71 pp, +0.27 pp]`) overall AIPW 95% CIs include zero. Only `LowRev_ShortTenure` had a segment 95% CI strictly below zero.
* **Retention cohort size and tail risk:** Only `1,745` customers called the retention team, producing wide segment CATE standard errors (`4.9` to `6.3 pp`) and a negative 5th-percentile Monte Carlo net revenue (`-$10,261.25`).
* **Two separate public datasets:** Customer churn (`Cell2Cell`) and multi-channel marketing spend (`Google Meridian`) come from distinct sources, so the retention allocator and channel MMM optimizer operate as modular companion engines rather than a single joined customer-to-ad-impression panel.
* **Simulated MMM and static steady-state curves:** `geo_all_channels.csv` is Google Meridian's simulated benchmark dataset, and the optimizer solves steady-state weekly Hill curves rather than dynamic multi-week flighting or full Bayesian hierarchical posterior sampling.
