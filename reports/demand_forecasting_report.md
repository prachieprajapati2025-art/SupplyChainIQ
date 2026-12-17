# SupplyChainIQ — Module 2: Monthly Demand Forecasting Report

> **Disclosure**: SYNTHETIC_DATA_PROOF_OF_CONCEPT: Trained and evaluated on simulated SupplyChainIQ DemandHistory records. Metrics demonstrate leak-free recursive quantile forecasting on synthetic data—not real-world demand accuracy.

## 1. Chronological Split & Recursive Safeguards

- **Series Count**: `400` (`material_id × region`)
- **Training Window**: `2026-01-01` to `2026-06-01` (`2400` supervised rows after 12-month lag warm-up)
- **Holdout Horizon**: `2026-07-01` to `2026-12-01` (`2400` observations; cutoff `2026-07-01`)
- **Recursive Feedback Path**: Holdout `actual_demand_units` stripped prior to forecasting; `P10`, `P50`, and `P90` share predicted `P50` feedback.

## 2. Holdout Model Comparison (Same Holdout Observations)

| Model | Obs | MAE | RMSE | WAPE (%) | sMAPE (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Naive (Last Value) | 2400 | 818.28 | 1155.68 | 20.78% | 21.20% |
| Seasonal Naive (t-12m) | 2400 | 480.29 | 688.60 | 12.20% | 12.41% |
| HistGradientBoosting (P50) | 2400 | 445.59 | 634.84 | 11.32% | 11.48% |
| XGBoost Quantile (P50) | 2400 | 452.02 | 664.68 | 11.48% | 11.31% |

- **XGBoost P50 vs Naive (`last_value`)**: WAPE delta `-9.30 pp` (improves: `True`)
- **XGBoost P50 vs Seasonal Naive (`t-12m`)**: WAPE delta `-0.72 pp` (improves: `True`)

## 3. Quantile Interval Evaluation (`P10`, `P50`, `P90`)

- **Pinball Loss**: `P10 = 90.83`, `P50 = 226.01`, `P90 = 125.06`
- **Empirical 80% Interval Coverage (`[P10, P90]`)**: `79.00%` (Mean Width: `1367.81` units)
- **Quantile Crossing Audit**: `1` raw crossings (`0.04%`); post-processed ordering `P10 <= P50 <= P90` verified: `True`
- **Post-Processing**: Clipped at 0.0 and sorted row-wise via numpy.sort to guarantee 0 <= P10 <= P50 <= P90.

## 4. Six-Month Recursive Horizon Breakdown

| Horizon | Period | Obs | XGB P50 MAE | XGB P50 WAPE (%) | Seasonal Naive WAPE (%) | 80% Coverage (%) | Mean Width |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| h=1 | 2026-07-01 | 400 | 375.38 | 9.90% | 11.84% | 84.25% | 1339.23 |
| h=2 | 2026-08-01 | 400 | 387.32 | 10.15% | 10.74% | 87.50% | 1332.43 |
| h=3 | 2026-09-01 | 400 | 447.34 | 11.56% | 11.58% | 79.50% | 1335.32 |
| h=4 | 2026-10-01 | 400 | 471.87 | 12.17% | 10.53% | 76.50% | 1332.48 |
| h=5 | 2026-11-01 | 400 | 574.95 | 13.44% | 16.14% | 68.75% | 1503.87 |
| h=6 | 2026-12-01 | 400 | 455.23 | 11.42% | 11.93% | 77.50% | 1363.55 |

## 5. Anti-Leakage Controls Verified

- Forbidden columns excluded from feature matrix: `actual_demand_units, forecast_baseline_units, id, period_date`
- Lag and rolling features use only strictly prior observations.
- Multi-step holdout predictions use predicted P50 feedback; `actual_demand_units` is unavailable during inference.
