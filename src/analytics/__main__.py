"""CLI entrypoint to inspect V1 vs V2 supplier risk rankings (`python -m src.analytics`)."""

from __future__ import annotations

from src.analytics.risk_scoring import (
    analyze_supplier_risk_portfolio,
    compare_supplier_risk_models,
)
from src.db.session import create_db_engine, create_session_factory, session_scope


def main() -> None:
    engine = create_db_engine()
    try:
        factory = create_session_factory(engine)
        with session_scope(factory) as session:
            comparison = compare_supplier_risk_models(session, top_n=5)
            v2_report = analyze_supplier_risk_portfolio(
                session,
                top_n=5,
                utilization_threshold_pct=85.0,
                scoring_mode="v2_calibrated",
            )
    finally:
        engine.dispose()

    print("=== Methodology Disclaimer ===")
    print(f"V1: {comparison.v1_methodology_note}")
    print(f"V2: {comparison.v2_methodology_note}")
    print(f"\nTotal Simulated Suppliers Scored: {comparison.total_suppliers}")
    print(f"V1 Tier Distribution: {comparison.v1_tier_distribution}")
    print(f"V2 Tier Distribution: {comparison.v2_tier_distribution}")
    print(f"Suppliers Changing Tier (V1 -> V2): {comparison.tier_change_count}")
    print(f"Governance-Escalated Suppliers under V2: {comparison.escalated_supplier_codes}")

    print("\n--- Top 5 Highest-Risk Suppliers (V2 Calibrated vs V1 Linear) ---")
    v1_lookup = {row.supplier_code: row for row in comparison.rows}
    for prof in v2_report.highest_risk_suppliers:
        k = prof.kpis
        cmp_row = v1_lookup[k.supplier_code]
        esc_info = (
            f" | Escalated: {prof.escalated_from_tier} -> {prof.risk_tier}"
            if prof.escalated_from_tier
            else ""
        )
        print(
            f"#{prof.risk_rank} {k.supplier_code} | {k.supplier_name} | "
            f"V2={prof.composite_risk_score:.2f} ({prof.risk_tier}){esc_info} | "
            f"V1={cmp_row.v1_score:.2f} ({cmp_row.v1_tier}) | "
            f"OTIF={k.otif_pct}% | AvgDelay={k.avg_delay_days}d | "
            f"Util={k.capacity_utilization_pct}% | SingleSrc={k.single_source_material_count}"
        )
        print(f"   V2 Contributions: {prof.driver_contributions}")
        print(f"   Why: {prof.summary_explanation}")

    print(
        f"\n--- Critical/High Single-Source Materials ({len(v2_report.critical_single_source_materials)}) ---"
    )
    for item in v2_report.critical_single_source_materials[:5]:
        print(
            f"{item.sku} ({item.criticality_tier}) | {item.material_name} | "
            f"Sole Supplier={item.sole_supplier_code} ({item.sole_supplier_region}) | "
            f"MarginImpact=${item.unit_margin_impact:.2f}/unit"
        )

    print(
        f"\n--- High Capacity Utilization Suppliers >= 85% ({len(v2_report.high_utilization_suppliers)}) ---"
    )
    for prof in v2_report.high_utilization_suppliers[:5]:
        k = prof.kpis
        print(
            f"{k.supplier_code} | {k.supplier_name} | Util={k.capacity_utilization_pct:.1f}% | "
            f"V2={prof.composite_risk_score:.2f} ({prof.risk_tier})"
        )


if __name__ == "__main__":
    main()
