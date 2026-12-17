"""Comprehensive tests for Module 1: Delivery Delay Prediction & Anti-Leakage."""

import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.db import create_db_engine, create_session_factory, init_db, session_scope
from src.data.seeder import seed_database
from src.models import (
    ALLOWED_FEATURES,
    FORBIDDEN_POST_OUTCOME_COLUMNS,
    METADATA_ONLY_COLUMNS,
    POC_DISCLAIMER,
    build_delay_features_from_frames,
    chronological_train_val_test_split,
    load_delay_dataset,
    train_and_evaluate_delay_models,
    validate_no_leakage,
)


def _mini_frames():
    """Create minimal DataFrames with known delivery arrival dates for strict leakage tests."""
    suppliers_df = pd.DataFrame(
        [
            {
                "id": 1,
                "tier": 1,
                "region": "APAC",
                "country": "Taiwan",
                "financial_health_score": 80.0,
                "geopolitical_risk_index": 40.0,
                "esg_score": 75.0,
                "capacity_utilization_pct": 85.0,
                "annual_capacity_units": 100_000,
                "payment_terms_days": 30,
            }
        ]
    )
    materials_df = pd.DataFrame(
        [
            {
                "id": 10,
                "category": "Semiconductors",
                "criticality_tier": "critical",
                "standard_unit_cost": 15.0,
                "unit_margin_impact": 45.0,
            }
        ]
    )
    links_df = pd.DataFrame(
        [
            {
                "supplier_id": 1,
                "material_id": 10,
                "lead_time_days": 14,
                "min_order_qty": 50,
                "max_monthly_capacity": 5000,
                "allocation_share_pct": 100.0,
                "is_primary": True,
            }
        ]
    )
    # PO-1 ordered Jan 1, arrived Jan 20 (late).
    # PO-2 ordered Jan 10 (BEFORE PO-1 arrived!), arrived Jan 15 (on-time).
    # PO-3 ordered Jan 25 (AFTER both PO-1 and PO-2 arrived!), arrived Feb 10 (late).
    # PO-4 open (must be excluded from delivered training dataset).
    po_df = pd.DataFrame(
        [
            {
                "id": 1,
                "po_number": "PO-1",
                "supplier_id": 1,
                "material_id": 10,
                "order_date": date(2026, 1, 1),
                "promised_delivery_date": date(2026, 1, 15),
                "actual_delivery_date": date(2026, 1, 20),
                "quantity_ordered": 100,
                "unit_price": 15.0,
                "freight_cost": 100.0,
                "transport_mode": "ocean",
                "port_congestion_index": 70.0,
                "weather_severity_index": 30.0,
                "status": "delivered",
                "delay_days": 5,
            },
            {
                "id": 2,
                "po_number": "PO-2",
                "supplier_id": 1,
                "material_id": 10,
                "order_date": date(2026, 1, 10),
                "promised_delivery_date": date(2026, 1, 24),
                "actual_delivery_date": date(2026, 1, 15),
                "quantity_ordered": 120,
                "unit_price": 15.0,
                "freight_cost": 120.0,
                "transport_mode": "air",
                "port_congestion_index": 20.0,
                "weather_severity_index": 10.0,
                "status": "delivered",
                "delay_days": -9,
            },
            {
                "id": 3,
                "po_number": "PO-3",
                "supplier_id": 1,
                "material_id": 10,
                "order_date": date(2026, 1, 25),
                "promised_delivery_date": date(2026, 2, 8),
                "actual_delivery_date": date(2026, 2, 10),
                "quantity_ordered": 200,
                "unit_price": 15.0,
                "freight_cost": 150.0,
                "transport_mode": "ocean",
                "port_congestion_index": 80.0,
                "weather_severity_index": 50.0,
                "status": "delivered",
                "delay_days": 2,
            },
            {
                "id": 4,
                "po_number": "PO-4-OPEN",
                "supplier_id": 1,
                "material_id": 10,
                "order_date": date(2026, 2, 1),
                "promised_delivery_date": date(2026, 2, 15),
                "actual_delivery_date": None,
                "quantity_ordered": 100,
                "unit_price": 15.0,
                "freight_cost": 90.0,
                "transport_mode": "ocean",
                "port_congestion_index": 40.0,
                "weather_severity_index": 20.0,
                "status": "open",
                "delay_days": None,
            },
        ]
    )
    # Event 1 on Jan 18 (visible to PO-3 on Jan 25, NOT visible to PO-1 or PO-2!)
    # Event 2 on Feb 5 (future for PO-1, PO-2, PO-3!)
    events_df = pd.DataFrame(
        [
            {
                "supplier_id": 1,
                "region": "APAC",
                "start_date": date(2026, 1, 18),
                "severity_score": 78.0,
            },
            {
                "supplier_id": None,
                "region": "APAC",
                "start_date": date(2026, 2, 5),
                "severity_score": 95.0,
            },
        ]
    )
    return po_df, suppliers_df, materials_df, links_df, events_df


def test_post_outcome_columns_blocked_from_feature_matrix() -> None:
    """validate_no_leakage rejects all post-outcome, metadata, and unlisted columns."""
    validate_no_leakage(list(ALLOWED_FEATURES))

    for forbidden_col in sorted(FORBIDDEN_POST_OUTCOME_COLUMNS | METADATA_ONLY_COLUMNS):
        with pytest.raises(ValueError, match="leakage|metadata|allowlist"):
            validate_no_leakage([*ALLOWED_FEATURES, forbidden_col])

    with pytest.raises(ValueError, match="allowlist"):
        validate_no_leakage([*ALLOWED_FEATURES, "unapproved_future_feature"])


def test_point_in_time_supplier_history_and_risk_events_prevent_future_leakage() -> None:
    """Historical late rate uses ONLY orders with actual_delivery_date < current order_date."""
    po_df, sup_df, mat_df, link_df, evt_df = _mini_frames()
    ds = build_delay_features_from_frames(po_df, sup_df, mat_df, link_df, evt_df)

    # Open PO excluded -> 3 delivered rows in chronological order: PO-1, PO-2, PO-3
    assert list(ds.metadata["po_number"]) == ["PO-1", "PO-2", "PO-3"]
    assert set(ds.X.columns) == set(ALLOWED_FEATURES)
    assert set(ds.X.columns).isdisjoint(FORBIDDEN_POST_OUTCOME_COLUMNS)

    # PO-1 (Jan 1): no prior delivered POs, no prior events
    assert ds.X.loc[0, "prior_supplier_delivered_count"] == 0.0
    assert np.isnan(ds.X.loc[0, "prior_supplier_late_rate"])
    assert ds.X.loc[0, "active_risk_event_count_30d"] == 0.0

    # PO-2 (Jan 10): PO-1 has NOT arrived yet (arrives Jan 20!), so prior count MUST be 0
    assert ds.X.loc[1, "prior_supplier_delivered_count"] == 0.0
    assert np.isnan(ds.X.loc[1, "prior_supplier_late_rate"])
    assert ds.X.loc[1, "active_risk_event_count_30d"] == 0.0

    # PO-3 (Jan 25): Both PO-1 (late) and PO-2 (on-time) arrived before Jan 25 -> late_rate = 0.5
    # Event 1 (Jan 18) is active; Event 2 (Feb 5) is in the future so excluded.
    assert ds.X.loc[2, "prior_supplier_delivered_count"] == 2.0
    assert ds.X.loc[2, "prior_supplier_late_rate"] == pytest.approx(0.5)
    assert ds.X.loc[2, "active_risk_event_count_30d"] == 1.0
    assert ds.X.loc[2, "max_risk_event_severity_30d"] == pytest.approx(78.0)


@pytest.fixture(scope="module")
def delay_training_fixture(tmp_path_factory):
    """Seed an isolated SQLite DB once and train Module 1 artifacts in tmp_path."""
    base_dir = tmp_path_factory.mktemp("delay_module1")
    db_file = base_dir / "delay_test.db"
    engine = create_db_engine(database_url=f"sqlite:///{db_file.as_posix()}")
    init_db(engine)
    factory = create_session_factory(engine)
    with session_scope(factory) as session:
        seed_database(session, seed=42)
        dataset = load_delay_dataset(session)
    engine.dispose()

    split = chronological_train_val_test_split(dataset)
    result = train_and_evaluate_delay_models(
        dataset,
        artifact_dir=base_dir / "artifacts" / "delay",
        report_dir=base_dir / "reports",
        seed=42,
    )
    return dataset, split, result, base_dir


def test_chronological_split_has_strict_time_order_and_untouched_balance(
    delay_training_fixture,
) -> None:
    """Train < Validation < Holdout-Test chronologically without artificial resampling."""
    dataset, split, _, _ = delay_training_fixture

    assert split.meta_train["order_date"].max() < split.meta_val["order_date"].min()
    assert split.meta_val["order_date"].max() < split.meta_test["order_date"].min()

    train_pos = set(split.meta_train["po_number"])
    val_pos = set(split.meta_val["po_number"])
    test_pos = set(split.meta_test["po_number"])
    assert train_pos.isdisjoint(val_pos)
    assert train_pos.isdisjoint(test_pos)
    assert val_pos.isdisjoint(test_pos)
    assert len(train_pos) + len(val_pos) + len(test_pos) == len(dataset.X)

    # Validation & test class balances remain natural (not artificially resampled to 50/50)
    assert 0.25 <= float(split.y_val.mean()) <= 0.48
    assert 0.25 <= float(split.y_test.mean()) <= 0.48


def test_models_outperform_dummy_baseline_and_calibration_improves_brier(
    delay_training_fixture,
) -> None:
    """Both Logistic Regression and XGBoost outperform Dummy; Platt calibration improves Brier/ECE."""
    _, _, result, _ = delay_training_fixture

    dummy = result.test_metrics["dummy_prior"]
    lr = result.test_metrics["logistic_regression"]
    xgb_raw = result.test_metrics["xgboost_raw"]
    xgb_cal = result.test_metrics["xgboost_calibrated"]

    assert dummy["roc_auc"] == pytest.approx(0.5, abs=1e-4)
    assert lr["roc_auc"] > 0.78
    assert lr["pr_auc"] > dummy["pr_auc"] + 0.25
    assert lr["f1"] > 0.60

    assert xgb_raw["roc_auc"] > lr["roc_auc"]
    assert xgb_raw["pr_auc"] > lr["pr_auc"]
    assert xgb_raw["brier_score"] < dummy["brier_score"]

    # Calibration preserves ranking ROC-AUC and improves Brier score & ECE vs uncalibrated XGBoost
    assert xgb_cal["roc_auc"] == pytest.approx(xgb_raw["roc_auc"], abs=1e-4)
    assert xgb_cal["brier_score"] <= xgb_raw["brier_score"]
    assert xgb_cal["expected_calibration_error"] <= xgb_raw["expected_calibration_error"]

    # Top predictors include the real operational drivers
    top_names = [item["feature"] for item in result.top_features[:5]]
    assert any(
        name in top_names
        for name in ("transport_mode", "capacity_utilization_pct", "port_congestion_index")
    )


def test_saved_artifacts_and_reports_load_and_disclose_poc(
    delay_training_fixture,
) -> None:
    """Saved joblib models predict cleanly and reports include synthetic PoC disclosure."""
    _, split, result, _ = delay_training_fixture

    for path_str in result.artifact_paths.values():
        assert Path(path_str).is_file()
    for path_str in result.report_paths.values():
        assert Path(path_str).is_file()

    # Load saved calibrated XGBoost model and run inference on holdout test
    cal_model = joblib.load(result.artifact_paths["xgboost_calibrated"])
    probs = cal_model.predict_proba(split.X_test)[:, 1]
    assert probs.shape == (len(split.X_test),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    md_text = Path(result.report_paths["markdown"]).read_text(encoding="utf-8")
    json_data = json.loads(Path(result.report_paths["json"]).read_text(encoding="utf-8"))
    assert POC_DISCLAIMER in md_text
    assert json_data["disclaimer"] == POC_DISCLAIMER


def test_delay_training_reproducible_for_same_seed(
    delay_training_fixture, tmp_path: Path
) -> None:
    """Running training twice with the same RANDOM_SEED yields identical test metrics."""
    dataset, _, result_a, _ = delay_training_fixture
    result_b = train_and_evaluate_delay_models(
        dataset,
        artifact_dir=tmp_path / "artifacts_b",
        report_dir=tmp_path / "reports_b",
        seed=42,
    )
    assert result_a.test_metrics == result_b.test_metrics
    assert result_a.top_features == result_b.top_features
