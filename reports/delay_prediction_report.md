# SupplyChainIQ — Module 1: Delivery Delay Prediction Report

> **Disclosure**: SYNTHETIC_DATA_PROOF_OF_CONCEPT: Trained and evaluated on simulated SupplyChainIQ purchase orders. Performance metrics demonstrate leak-free ML engineering and signal recovery on synthetic data, not real-world accuracy.

## 1. Chronological Data Splits & Class Balance

| Split | Rows | Late Count | On-Time Count | Late Rate | Date Range |
| :--- | ---: | ---: | ---: | ---: | :--- |
| train | 1523 | 599 | 924 | 39.33% | 2024-12-11 to 2026-03-22 |
| validation | 350 | 122 | 228 | 34.86% | 2026-03-23 to 2026-07-08 |
| holdout_test | 470 | 178 | 292 | 37.87% | 2026-07-09 to 2026-11-30 |

## 2. Holdout Test Evaluation (Untouched Until Final Evaluation)

| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier Score | ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy Prior | 0.500 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.3787 | 0.2355 | 0.0146 |
| Logistic Regression | 0.500 | 0.7283 | 0.7528 | 0.7403 | 0.8788 | 0.8397 | 0.1379 | 0.0460 |
| XGBoost (Raw) | 0.500 | 0.7394 | 0.7809 | 0.7596 | 0.8959 | 0.8697 | 0.1281 | 0.0665 |
| XGBoost (Calibrated) | 0.320 | 0.6757 | 0.8427 | 0.7500 | 0.8959 | 0.8697 | 0.1246 | 0.0496 |

## 3. Strongest Delay Predictors (Validation Permutation Importance + XGBoost Gain)

| Rank | Pre-Order Feature | Val ROC-AUC Drop | XGB Gain Share |
| ---: | :--- | ---: | ---: |
| 1 | `transport_mode` | 0.06847 | 0.2393 |
| 2 | `capacity_utilization_pct` | 0.06435 | 0.0726 |
| 3 | `port_congestion_index` | 0.05166 | 0.0451 |
| 4 | `weather_severity_index` | 0.03866 | 0.0312 |
| 5 | `freight_to_value_ratio` | 0.01393 | 0.0249 |
| 6 | `financial_health_score` | 0.00174 | 0.0202 |
| 7 | `allocation_share_pct` | 0.00094 | 0.0217 |
| 8 | `unit_price` | 0.00063 | 0.0155 |
| 9 | `payment_terms_days` | 0.00053 | 0.0178 |
| 10 | `promised_lead_time_days` | 0.00048 | 0.0172 |
| 11 | `prior_supplier_late_rate` | 0.00046 | 0.0812 |
| 12 | `order_value` | 0.00033 | 0.0160 |

## 4. Anti-Leakage Controls Verified

- Forbidden post-outcome columns excluded: `actual_delivery_date, actual_transit_days, defect_rate, defective_units, delay_days, is_late, quantity_received, shortage_qty, status`
- Chronological split performed prior to fitting `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, models, or calibration.
- `prior_supplier_late_rate` computed strictly from delivered POs where `actual_delivery_date < current.order_date`.
- Probability calibration (`sigmoid`) and classification threshold selection performed strictly on validation split.
