"""Tests for supplier operational KPIs, rule-based risk scoring, and portfolio analysis."""

from datetime import date
from math import sqrt
from pathlib import Path

import pytest

from src.analytics import (
    METHODOLOGY_NOTE,
    RISK_WEIGHTS,
    SupplierKPIs,
    analyze_supplier_risk_portfolio,
    assign_risk_tier,
    compute_supplier_kpis,
    score_supplier,
)
from src.data import seed_database
from src.db import (
    Material,
    PurchaseOrder,
    RiskEvent,
    Supplier,
    SupplierMaterial,
    create_db_engine,
    create_session_factory,
    init_db,
    session_scope,
)


@pytest.fixture()
def isolated_db(tmp_path: Path):
    """Provide a clean SQLite session factory for deterministic KPI unit tests."""
    db_file = tmp_path / "analytics_unit.db"
    engine = create_db_engine(database_url=f"sqlite:///{db_file.as_posix()}")
    init_db(engine)
    factory = create_session_factory(engine)
    try:
        yield factory
    finally:
        engine.dispose()


def _base_kpi(**overrides) -> SupplierKPIs:
    defaults = dict(
        supplier_id=1,
        supplier_code="TST-SUP-001",
        supplier_name="Test Supplier",
        region="EMEA",
        country="Germany",
        tier=1,
        category="Semiconductors",
        is_active=True,
        financial_health_score=80.0,
        geopolitical_risk_index=25.0,
        esg_score=80.0,
        annual_capacity_units=100_000,
        capacity_utilization_pct=70.0,
        total_po_count=10,
        delivered_po_count=10,
        on_time_rate_pct=90.0,
        otif_pct=80.0,
        avg_delay_days=0.8,
        lead_time_std_days=1.5,
        defect_rate_pct=0.5,
        total_spend=50_000.0,
        spend_share_pct=2.0,
        supplied_material_count=2,
        single_source_material_count=0,
        critical_single_source_count=0,
        single_source_exposure_pct=0.0,
        direct_risk_event_count=0,
        avg_risk_event_severity=0.0,
    )
    defaults.update(overrides)
    return SupplierKPIs(**defaults)


def test_kpi_calculation_accuracy_from_database_records(isolated_db) -> None:
    """Verify exact OTIF, on-time rate, avg delay, transit std, defect rate, spend share, and single-source exposure."""
    with session_scope(isolated_db) as session:
        sup_a = Supplier(
            supplier_code="SUP-A",
            name="Alpha Components",
            country="Germany",
            region="EMEA",
            tier=1,
            category="Electronics",
            financial_health_score=85.0,
            geopolitical_risk_index=20.0,
            esg_score=82.0,
            annual_capacity_units=200_000,
            capacity_utilization_pct=75.0,
        )
        sup_b = Supplier(
            supplier_code="SUP-B",
            name="Beta Components",
            country="United States",
            region="NAM",
            tier=1,
            category="Electronics",
            financial_health_score=88.0,
            geopolitical_risk_index=18.0,
            esg_score=84.0,
            annual_capacity_units=150_000,
            capacity_utilization_pct=60.0,
        )
        mat_single = Material(
            sku="SKU-SINGLE",
            name="Sole-Sourced Chip",
            category="Electronics",
            criticality_tier="critical",
            standard_unit_cost=10.0,
            unit_margin_impact=50.0,
        )
        mat_multi = Material(
            sku="SKU-MULTI",
            name="Dual-Sourced Resistor",
            category="Electronics",
            criticality_tier="medium",
            standard_unit_cost=2.0,
            unit_margin_impact=5.0,
        )
        session.add_all([sup_a, sup_b, mat_single, mat_multi])
        session.flush()

        # SUP-A supplies both SKUs (SKU-SINGLE exclusively; SKU-MULTI shared with SUP-B)
        session.add_all(
            [
                SupplierMaterial(
                    supplier_id=sup_a.id,
                    material_id=mat_single.id,
                    unit_cost=10.0,
                    lead_time_days=10,
                    min_order_qty=10,
                    max_monthly_capacity=5000,
                    allocation_share_pct=100.0,
                    is_primary=True,
                ),
                SupplierMaterial(
                    supplier_id=sup_a.id,
                    material_id=mat_multi.id,
                    unit_cost=2.0,
                    lead_time_days=10,
                    min_order_qty=10,
                    max_monthly_capacity=5000,
                    allocation_share_pct=50.0,
                    is_primary=True,
                ),
                SupplierMaterial(
                    supplier_id=sup_b.id,
                    material_id=mat_multi.id,
                    unit_cost=2.2,
                    lead_time_days=12,
                    min_order_qty=10,
                    max_monthly_capacity=5000,
                    allocation_share_pct=50.0,
                    is_primary=False,
                ),
            ]
        )

        # SUP-A has 3 delivered POs + 1 cancelled PO:
        # PO1: on-time (delay=0), in-full (100/100), 1 defect, transit=10d, spend=100*10+50=1050
        # PO2: on-time (delay=-1), short (90/100), 2 defects, transit=9d, spend=100*10+50=1050
        # PO3: late (delay=6), in-full (100/100), 0 defects, transit=16d, spend=100*10+100=1100
        # PO4: cancelled (excluded from spend and delivery metrics)
        session.add_all(
            [
                PurchaseOrder(
                    po_number="PO-1",
                    supplier_id=sup_a.id,
                    material_id=mat_single.id,
                    order_date=date(2026, 1, 1),
                    promised_delivery_date=date(2026, 1, 11),
                    actual_delivery_date=date(2026, 1, 11),
                    quantity_ordered=100,
                    quantity_received=100,
                    defective_units=1,
                    unit_price=10.0,
                    freight_cost=50.0,
                    status="delivered",
                    delay_days=0,
                ),
                PurchaseOrder(
                    po_number="PO-2",
                    supplier_id=sup_a.id,
                    material_id=mat_single.id,
                    order_date=date(2026, 2, 1),
                    promised_delivery_date=date(2026, 2, 11),
                    actual_delivery_date=date(2026, 2, 10),
                    quantity_ordered=100,
                    quantity_received=90,
                    defective_units=2,
                    unit_price=10.0,
                    freight_cost=50.0,
                    status="delivered",
                    delay_days=-1,
                ),
                PurchaseOrder(
                    po_number="PO-3",
                    supplier_id=sup_a.id,
                    material_id=mat_multi.id,
                    order_date=date(2026, 3, 1),
                    promised_delivery_date=date(2026, 3, 11),
                    actual_delivery_date=date(2026, 3, 17),
                    quantity_ordered=100,
                    quantity_received=100,
                    defective_units=0,
                    unit_price=10.0,
                    freight_cost=100.0,
                    status="delivered",
                    delay_days=6,
                ),
                PurchaseOrder(
                    po_number="PO-4",
                    supplier_id=sup_a.id,
                    material_id=mat_single.id,
                    order_date=date(2026, 4, 1),
                    promised_delivery_date=date(2026, 4, 11),
                    quantity_ordered=500,
                    unit_price=10.0,
                    status="cancelled",
                ),
                # SUP-B spend = 800 to verify spend_share_pct = 3200 / 4000 = 80%
                PurchaseOrder(
                    po_number="PO-5",
                    supplier_id=sup_b.id,
                    material_id=mat_multi.id,
                    order_date=date(2026, 4, 2),
                    promised_delivery_date=date(2026, 4, 14),
                    actual_delivery_date=date(2026, 4, 14),
                    quantity_ordered=400,
                    quantity_received=400,
                    defective_units=0,
                    unit_price=2.0,
                    freight_cost=0.0,
                    status="delivered",
                    delay_days=0,
                ),
            ]
        )

    with session_scope(isolated_db) as session:
        kpis_by_code = {k.supplier_code: k for k in compute_supplier_kpis(session)}

    kpi_a = kpis_by_code["SUP-A"]
    assert kpi_a.total_po_count == 4
    assert kpi_a.delivered_po_count == 3
    # 2 of 3 delivered POs had delay <= 0 -> 66.67%
    assert kpi_a.on_time_rate_pct == pytest.approx(66.67, abs=0.01)
    # Only PO-1 was both on-time and in-full -> 33.33%
    assert kpi_a.otif_pct == pytest.approx(33.33, abs=0.01)
    # Positive delays = [0, 0, 6] -> avg = 2.0
    assert kpi_a.avg_delay_days == pytest.approx(2.0, abs=0.01)
    # Transit days = [10, 9, 16] -> mean = 11.6667, sample std = sqrt(((1.6667^2 + 2.6667^2 + 4.3333^2)/2))
    expected_std = sqrt(((10 - 35 / 3) ** 2 + (9 - 35 / 3) ** 2 + (16 - 35 / 3) ** 2) / 2)
    assert kpi_a.lead_time_std_days == pytest.approx(expected_std, abs=0.02)
    # Defects = 3 / 290 received = 1.034%
    assert kpi_a.defect_rate_pct == pytest.approx((3 / 290) * 100.0, abs=0.005)
    # Spend = 3200 / (3200 + 800) = 80.0%
    assert kpi_a.total_spend == pytest.approx(3200.0, abs=0.01)
    assert kpi_a.spend_share_pct == pytest.approx(80.0, abs=0.01)
    assert kpi_a.supplied_material_count == 2
    assert kpi_a.single_source_material_count == 1
    assert kpi_a.critical_single_source_count == 1
    assert kpi_a.single_source_exposure_pct == pytest.approx(50.0, abs=0.01)


def test_risk_weights_and_score_boundaries() -> None:
    """Weights sum to 1.0 and extreme KPIs remain strictly bounded within [0, 100]."""
    assert sum(RISK_WEIGHTS.values()) == pytest.approx(1.0, abs=1e-9)

    best_case = _base_kpi(
        financial_health_score=100.0,
        geopolitical_risk_index=0.0,
        esg_score=100.0,
        capacity_utilization_pct=0.0,
        on_time_rate_pct=100.0,
        otif_pct=100.0,
        avg_delay_days=0.0,
        lead_time_std_days=0.0,
        defect_rate_pct=0.0,
        spend_share_pct=0.0,
        single_source_material_count=0,
        critical_single_source_count=0,
        single_source_exposure_pct=0.0,
        direct_risk_event_count=0,
        avg_risk_event_severity=0.0,
    )
    worst_case = _base_kpi(
        financial_health_score=0.0,
        geopolitical_risk_index=100.0,
        esg_score=0.0,
        capacity_utilization_pct=100.0,
        on_time_rate_pct=0.0,
        otif_pct=0.0,
        avg_delay_days=25.0,
        lead_time_std_days=20.0,
        defect_rate_pct=10.0,
        spend_share_pct=25.0,
        single_source_material_count=5,
        critical_single_source_count=3,
        single_source_exposure_pct=100.0,
        direct_risk_event_count=8,
        avg_risk_event_severity=95.0,
    )

    best_prof = score_supplier(best_case)
    worst_prof = score_supplier(worst_case)

    assert best_prof.composite_risk_score == 0.0
    assert best_prof.risk_tier == "Low"
    assert worst_prof.composite_risk_score == 100.0
    assert worst_prof.risk_tier == "Critical"
    assert "Not an ML prediction" in best_prof.methodology_note
    assert sum(best_prof.driver_contributions.values()) == pytest.approx(
        best_prof.composite_risk_score, abs=0.05
    )
    assert sum(worst_prof.driver_contributions.values()) == pytest.approx(
        worst_prof.composite_risk_score, abs=0.05
    )


@pytest.mark.parametrize(
    ("score", "expected_tier"),
    [
        (0.0, "Low"),
        (24.99, "Low"),
        (25.0, "Medium"),
        (49.99, "Medium"),
        (50.0, "High"),
        (74.99, "High"),
        (75.0, "Critical"),
        (100.0, "Critical"),
    ],
)
def test_risk_tier_assignment_boundaries(score: float, expected_tier: str) -> None:
    """Verify exact tier boundary thresholds."""
    assert assign_risk_tier(score) == expected_tier


def test_single_source_dependency_increases_risk_score() -> None:
    """An identical supplier with single-source exposure receives a higher risk score."""
    multi_sourced = _base_kpi(
        single_source_material_count=0,
        critical_single_source_count=0,
        single_source_exposure_pct=0.0,
    )
    single_sourced = _base_kpi(
        single_source_material_count=2,
        critical_single_source_count=1,
        single_source_exposure_pct=100.0,
    )

    multi_prof = score_supplier(multi_sourced)
    single_prof = score_supplier(single_sourced)

    assert single_prof.composite_risk_score > multi_prof.composite_risk_score
    assert single_prof.driver_scores["single_source_dependency"] > 0.0
    assert multi_prof.driver_scores["single_source_dependency"] == 0.0
    assert any("Sole qualified supplier" in msg for msg in single_prof.explanation_reasons)


def test_supplier_with_zero_purchase_orders_handled_gracefully(isolated_db) -> None:
    """Suppliers with zero POs compute cleanly without division-by-zero errors."""
    with session_scope(isolated_db) as session:
        session.add(
            Supplier(
                supplier_code="SUP-ZERO",
                name="Zero History Vendor",
                country="Canada",
                region="NAM",
                tier=2,
                category="Packaging & Logistics",
                financial_health_score=74.0,
                geopolitical_risk_index=20.0,
                esg_score=75.0,
                annual_capacity_units=80_000,
                capacity_utilization_pct=55.0,
            )
        )

    with session_scope(isolated_db) as session:
        kpis = compute_supplier_kpis(session)

    assert len(kpis) == 1
    zero_kpi = kpis[0]
    assert zero_kpi.total_po_count == 0
    assert zero_kpi.delivered_po_count == 0
    assert zero_kpi.on_time_rate_pct is None
    assert zero_kpi.otif_pct is None
    assert zero_kpi.avg_delay_days is None
    assert zero_kpi.lead_time_std_days is None
    assert zero_kpi.defect_rate_pct is None
    assert zero_kpi.total_spend == 0.0

    profile = score_supplier(zero_kpi)
    assert 0.0 <= profile.composite_risk_score <= 100.0
    assert profile.driver_scores["delivery_reliability"] == 35.0
    assert any("No delivered PO history" in msg for msg in profile.explanation_reasons)


def test_portfolio_risk_analysis_on_seeded_dataset(tmp_path: Path) -> None:
    """Verify full risk analysis pipeline over the realistic 50-supplier seeded dataset."""
    db_file = tmp_path / "portfolio_seeded.db"
    engine = create_db_engine(database_url=f"sqlite:///{db_file.as_posix()}")
    try:
        init_db(engine)
        factory = create_session_factory(engine)
        with session_scope(factory) as session:
            seed_database(session, seed=42)
            report = analyze_supplier_risk_portfolio(
                session, top_n=10, utilization_threshold_pct=85.0
            )

        assert report.methodology_note == METHODOLOGY_NOTE
        assert report.total_suppliers == 50
        assert sum(report.tier_distribution.values()) == 50
        assert len(report.highest_risk_suppliers) == 10
        assert len(report.critical_single_source_materials) > 0
        assert len(report.high_utilization_suppliers) > 0

        # Confirm strict descending risk ranking
        scores = [p.composite_risk_score for p in report.ranked_profiles]
        assert scores == sorted(scores, reverse=True)
        assert [p.risk_rank for p in report.ranked_profiles] == list(range(1, 51))
    finally:
        engine.dispose()
