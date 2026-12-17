"""Tests for V2 calibrated risk scoring, governance escalations, and V1 comparison."""

from pathlib import Path

import pytest

from src.analytics import (
    METHODOLOGY_NOTE,
    RISK_WEIGHTS,
    V2_METHODOLOGY_NOTE,
    V2_PEAK_BLEND,
    V2_RISK_WEIGHTS,
    V2_TIER_THRESHOLDS,
    SupplierKPIs,
    analyze_supplier_risk_portfolio,
    assign_risk_tier,
    compare_kpis_risk_models,
    compare_supplier_risk_models,
    rank_suppliers_by_risk,
    score_supplier,
)
from src.data import get_dataset_statistics, seed_database
from src.db import create_db_engine, create_session_factory, init_db, session_scope


def _scenario_kpi(**overrides) -> SupplierKPIs:
    defaults = dict(
        supplier_id=1,
        supplier_code="SCEN-SUP-001",
        supplier_name="Scenario Vendor [Simulated]",
        region="EMEA",
        country="Germany",
        tier=1,
        category="Semiconductors",
        is_active=True,
        financial_health_score=82.0,
        geopolitical_risk_index=25.0,
        esg_score=80.0,
        annual_capacity_units=300_000,
        capacity_utilization_pct=65.0,
        total_po_count=40,
        delivered_po_count=40,
        on_time_rate_pct=92.0,
        otif_pct=88.0,
        avg_delay_days=0.3,
        lead_time_std_days=1.2,
        defect_rate_pct=0.4,
        total_spend=250_000.0,
        spend_share_pct=2.0,
        supplied_material_count=3,
        single_source_material_count=0,
        critical_single_source_count=0,
        single_source_exposure_pct=0.0,
        direct_risk_event_count=0,
        avg_risk_event_severity=0.0,
    )
    defaults.update(overrides)
    return SupplierKPIs(**defaults)


def test_v1_backward_compatibility_and_v2_metadata() -> None:
    """Default scoring preserves V1 identically; V2 documents simulated calibration."""
    kpi = _scenario_kpi(otif_pct=55.0, avg_delay_days=2.1, capacity_utilization_pct=83.0)

    default_prof = score_supplier(kpi)
    v1_explicit = score_supplier(kpi, scoring_mode="v1_linear")

    assert default_prof == v1_explicit
    assert default_prof.scoring_mode == "v1_linear"
    assert default_prof.escalated_from_tier is None
    assert default_prof.methodology_note == METHODOLOGY_NOTE
    assert sum(RISK_WEIGHTS.values()) == pytest.approx(1.0, abs=1e-9)

    assert sum(V2_RISK_WEIGHTS.values()) == pytest.approx(1.0, abs=1e-9)
    assert V2_PEAK_BLEND == pytest.approx(0.20, abs=1e-9)
    assert V2_TIER_THRESHOLDS == ((25.0, "Low"), (48.0, "Medium"), (70.0, "High"))
    assert "simulated" in V2_METHODOLOGY_NOTE.lower()
    assert "not validated against real-world supplier failures" in V2_METHODOLOGY_NOTE.lower()

    with pytest.raises(ValueError, match="Unsupported scoring_mode"):
        score_supplier(kpi, scoring_mode="invalid_mode")  # type: ignore[arg-type]


def test_v2_score_bounds_and_contributions_sum() -> None:
    """V2 composite scores remain strictly within [0, 100] and match contribution sum."""
    best = _scenario_kpi(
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
    )
    worst = _scenario_kpi(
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

    best_v2 = score_supplier(best, scoring_mode="v2_calibrated")
    worst_v2 = score_supplier(worst, scoring_mode="v2_calibrated")

    assert best_v2.composite_risk_score == 0.0
    assert best_v2.risk_tier == "Low"
    assert worst_v2.composite_risk_score == 100.0
    assert worst_v2.risk_tier == "Critical"
    assert "peak_risk_concentration" in worst_v2.driver_contributions
    assert sum(best_v2.driver_contributions.values()) == pytest.approx(0.0, abs=0.05)
    assert sum(worst_v2.driver_contributions.values()) == pytest.approx(100.0, abs=0.05)


@pytest.mark.parametrize(
    ("score", "expected_tier"),
    [
        (0.0, "Low"),
        (24.99, "Low"),
        (25.0, "Medium"),
        (47.99, "Medium"),
        (48.0, "High"),
        (69.99, "High"),
        (70.0, "Critical"),
        (100.0, "Critical"),
    ],
)
def test_v2_tier_threshold_boundaries(score: float, expected_tier: str) -> None:
    """Verify exact V2 thresholds (25 / 48 / 70)."""
    assert assign_risk_tier(score, thresholds=V2_TIER_THRESHOLDS) == expected_tier


def test_stress_scenarios_v1_vs_v2_behavior() -> None:
    """Verify all four audit stress scenarios behave as calibrated under V2 while V1 stays unchanged."""
    # S1: OTIF < 10%
    s1 = _scenario_kpi(
        supplier_code="S1-OTIF",
        otif_pct=5.0,
        on_time_rate_pct=8.0,
        avg_delay_days=5.2,
        lead_time_std_days=5.8,
    )
    s1_v1 = score_supplier(s1, scoring_mode="v1_linear")
    s1_v2 = score_supplier(s1, scoring_mode="v2_calibrated")
    assert s1_v1.risk_tier == "Medium"
    assert s1_v2.risk_tier == "High"
    assert s1_v2.escalated_from_tier == "Medium"
    assert any("Governance escalation (Medium -> High)" in msg for msg in s1_v2.explanation_reasons)

    # S2: Utilization > 90% alone (delivery still healthy) -> Medium watch, no false High alarm
    s2 = _scenario_kpi(supplier_code="S2-UTIL", capacity_utilization_pct=94.0)
    s2_v1 = score_supplier(s2, scoring_mode="v1_linear")
    s2_v2 = score_supplier(s2, scoring_mode="v2_calibrated")
    assert s2_v1.risk_tier == "Low"
    assert s2_v2.risk_tier == "Medium"
    assert s2_v2.escalated_from_tier is None

    # S3: Critical single-source dependency
    s3 = _scenario_kpi(
        supplier_code="S3-CRIT-SS",
        supplied_material_count=2,
        single_source_material_count=2,
        critical_single_source_count=2,
        single_source_exposure_pct=100.0,
    )
    s3_v1 = score_supplier(s3, scoring_mode="v1_linear")
    s3_v2 = score_supplier(s3, scoring_mode="v2_calibrated")
    assert s3_v1.risk_tier == "Medium"
    assert s3_v2.risk_tier == "High"
    assert s3_v2.escalated_from_tier == "Medium"
    assert any("Governance escalation (Medium -> High)" in msg for msg in s3_v2.explanation_reasons)

    # S4: Multiple severe drivers simultaneously
    s4 = _scenario_kpi(
        supplier_code="S4-MULTI",
        otif_pct=8.0,
        on_time_rate_pct=10.0,
        avg_delay_days=5.5,
        lead_time_std_days=6.0,
        capacity_utilization_pct=93.0,
        financial_health_score=42.0,
        defect_rate_pct=2.2,
        geopolitical_risk_index=72.0,
        direct_risk_event_count=3,
        avg_risk_event_severity=70.0,
        supplied_material_count=2,
        single_source_material_count=2,
        critical_single_source_count=1,
        single_source_exposure_pct=100.0,
    )
    s4_v1 = score_supplier(s4, scoring_mode="v1_linear")
    s4_v2 = score_supplier(s4, scoring_mode="v2_calibrated")
    assert s4_v1.risk_tier == "High"
    assert s4_v2.composite_risk_score >= 70.0
    assert s4_v2.risk_tier == "Critical"


def test_escalation_rule_3_and_non_double_counting_of_delivery_capacity() -> None:
    """Correlated delivery+capacity count as ONE operational pillar; two orthogonal pillars escalate to Critical."""
    # Case A: BOTH delivery_reliability >= 75 and capacity_pressure >= 75,
    # while financial, geopolitical, and single-source are healthy (<70).
    # Should escalate to High (Rule 1), NOT Critical (Rule 3).
    correlated_only = _scenario_kpi(
        supplier_code="CORR-ONLY",
        otif_pct=5.0,
        on_time_rate_pct=8.0,
        avg_delay_days=5.5,
        lead_time_std_days=6.0,
        capacity_utilization_pct=94.0,
        financial_health_score=90.0,
        geopolitical_risk_index=15.0,
        esg_score=90.0,
        single_source_material_count=0,
    )
    corr_prof = score_supplier(correlated_only, scoring_mode="v2_calibrated")
    assert corr_prof.driver_scores["delivery_reliability"] >= 75.0
    assert corr_prof.driver_scores["capacity_pressure"] >= 75.0
    assert corr_prof.composite_risk_score < 70.0
    assert corr_prof.risk_tier == "High"
    assert corr_prof.escalated_from_tier == "Medium"

    # Case B: Operational execution pillar >= 70 AND single-source pillar >= 70
    # with base blended score still below 70 -> Rule 3 escalates to Critical.
    two_orthogonal = _scenario_kpi(
        supplier_code="ORTHO-2",
        otif_pct=12.0,
        on_time_rate_pct=15.0,
        avg_delay_days=4.8,
        lead_time_std_days=5.0,
        capacity_utilization_pct=60.0,
        financial_health_score=90.0,
        geopolitical_risk_index=15.0,
        esg_score=90.0,
        supplied_material_count=2,
        single_source_material_count=2,
        critical_single_source_count=2,
        single_source_exposure_pct=100.0,
    )
    ortho_prof = score_supplier(two_orthogonal, scoring_mode="v2_calibrated")
    assert ortho_prof.driver_scores["delivery_reliability"] >= 70.0
    assert ortho_prof.driver_scores["single_source_dependency"] >= 70.0
    assert ortho_prof.composite_risk_score < 70.0
    assert ortho_prof.risk_tier == "Critical"
    assert ortho_prof.escalated_from_tier == "High"
    assert any("-> Critical)" in msg for msg in ortho_prof.explanation_reasons)


def test_side_by_side_comparison_on_seeded_database(tmp_path: Path) -> None:
    """Compare V1 vs V2 across all 50 seeded suppliers without mutating database records."""
    db_file = tmp_path / "compare_v1_v2.db"
    engine = create_db_engine(database_url=f"sqlite:///{db_file.as_posix()}")
    try:
        init_db(engine)
        factory = create_session_factory(engine)
        with session_scope(factory) as session:
            seed_database(session, seed=42)
            stats_before = get_dataset_statistics(session)
            comparison = compare_supplier_risk_models(session, top_n=5)
            v1_report = analyze_supplier_risk_portfolio(session, scoring_mode="v1_linear")
            v2_report = analyze_supplier_risk_portfolio(session, scoring_mode="v2_calibrated")
            stats_after = get_dataset_statistics(session)

        assert stats_before["table_counts"] == stats_after["table_counts"]
        assert comparison.total_suppliers == 50
        assert len(comparison.rows) == 50
        assert comparison.v1_tier_distribution == v1_report.tier_distribution
        assert comparison.v2_tier_distribution == v2_report.tier_distribution
        assert comparison.v1_tier_distribution["High"] == 0
        assert comparison.v2_tier_distribution["High"] >= 1
        assert len(comparison.top_v2_suppliers) == 5
        assert v2_report.scoring_mode == "v2_calibrated"

        # Top V2 scores are strictly ranked descending
        v2_scores = [r.v2_score for r in comparison.rows]
        assert v2_scores == sorted(v2_scores, reverse=True)
    finally:
        engine.dispose()


def test_rank_suppliers_by_risk_supports_both_modes() -> None:
    """rank_suppliers_by_risk assigns ranks 1..N under both V1 and V2."""
    kpis = [
        _scenario_kpi(supplier_id=1, supplier_code="A-LOW", otif_pct=96.0, avg_delay_days=0.0),
        _scenario_kpi(
            supplier_id=2,
            supplier_code="B-HIGH",
            otif_pct=5.0,
            avg_delay_days=5.5,
            lead_time_std_days=5.5,
        ),
    ]
    v1_ranked = rank_suppliers_by_risk(kpis, scoring_mode="v1_linear")
    v2_ranked = rank_suppliers_by_risk(kpis, scoring_mode="v2_calibrated")

    assert [p.kpis.supplier_code for p in v1_ranked] == ["B-HIGH", "A-LOW"]
    assert [p.kpis.supplier_code for p in v2_ranked] == ["B-HIGH", "A-LOW"]
    assert v1_ranked[0].risk_tier == "Medium"
    assert v2_ranked[0].risk_tier == "High"
