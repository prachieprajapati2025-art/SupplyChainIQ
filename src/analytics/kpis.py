"""Supplier operational KPI calculation engine backed by SQLAlchemy records.

All metrics are computed directly from database records (PurchaseOrder,
SupplierMaterial, Material, Supplier, and RiskEvent). No scores or KPIs are
hardcoded.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from math import sqrt
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.db.models import Material, PurchaseOrder, RiskEvent, Supplier, SupplierMaterial


@dataclass(frozen=True)
class SupplierKPIs:
    """Operational and structural KPIs computed for a single supplier."""

    supplier_id: int
    supplier_code: str
    supplier_name: str
    region: str
    country: str
    tier: int
    category: str
    is_active: bool

    # Structural vendor health & capacity metrics
    financial_health_score: float
    geopolitical_risk_index: float
    esg_score: float
    annual_capacity_units: int
    capacity_utilization_pct: float

    # Purchase order operational metrics
    total_po_count: int
    delivered_po_count: int
    on_time_rate_pct: float | None
    otif_pct: float | None
    avg_delay_days: float | None
    lead_time_std_days: float | None
    defect_rate_pct: float | None

    # Commercial & sourcing dependency metrics
    total_spend: float
    spend_share_pct: float
    supplied_material_count: int
    single_source_material_count: int
    critical_single_source_count: int
    single_source_exposure_pct: float

    # Historical disruption activity
    direct_risk_event_count: int
    avg_risk_event_severity: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sample_std(values: list[float]) -> float:
    """Compute sample standard deviation, returning 0.0 when fewer than 2 points exist."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    return sqrt(variance)


def compute_supplier_kpis(session: Session) -> list[SupplierKPIs]:
    """Compute operational and sourcing KPIs for every supplier in the database.

    Definitions:
    - On-Time Delivery Rate: % of delivered POs with ``delay_days <= 0``.
    - OTIF %: % of delivered POs that are both on-time (``delay_days <= 0``) and
      in-full (``quantity_received >= quantity_ordered``).
    - Average Delay Days: Mean of ``max(0, delay_days)`` over delivered POs
      (early deliveries contribute 0 delay days).
    - Lead-Time Variability: Sample standard deviation of actual transit days
      ``(actual_delivery_date - order_date).days`` over delivered POs.
    - Defect Rate %: ``sum(defective_units) / sum(quantity_received) * 100`` on delivered POs.
    - Spend Concentration %: Supplier's non-cancelled PO spend divided by total
      portfolio non-cancelled PO spend.
    - Single-Source Exposure %: % of a supplier's qualified SKUs for which this
      supplier is the sole qualified source.
    """
    suppliers = list(session.execute(select(Supplier).order_by(Supplier.supplier_code)).scalars())
    if not suppliers:
        return []

    materials_by_id = {
        m.id: m for m in session.execute(select(Material)).scalars()
    }
    sourcing_links = list(session.execute(select(SupplierMaterial)).scalars())
    purchase_orders = list(session.execute(select(PurchaseOrder)).scalars())
    risk_events = list(session.execute(select(RiskEvent)).scalars())

    # Map materials -> qualified supplier IDs to detect single-source dependencies
    qualified_suppliers_per_material: dict[int, set[int]] = defaultdict(set)
    links_by_supplier: dict[int, list[SupplierMaterial]] = defaultdict(list)
    for link in sourcing_links:
        links_by_supplier[link.supplier_id].append(link)
        if link.is_qualified:
            qualified_suppliers_per_material[link.material_id].add(link.supplier_id)

    # Group POs and compute total portfolio non-cancelled spend
    pos_by_supplier: dict[int, list[PurchaseOrder]] = defaultdict(list)
    total_portfolio_spend = 0.0
    for po in purchase_orders:
        pos_by_supplier[po.supplier_id].append(po)
        if po.status != "cancelled":
            total_portfolio_spend += (po.quantity_ordered * po.unit_price) + po.freight_cost

    # Group direct risk events per supplier
    events_by_supplier: dict[int, list[RiskEvent]] = defaultdict(list)
    for evt in risk_events:
        if evt.supplier_id is not None:
            events_by_supplier[evt.supplier_id].append(evt)

    results: list[SupplierKPIs] = []
    for sup in suppliers:
        sup_pos = pos_by_supplier.get(sup.id, [])
        non_cancelled_pos = [po for po in sup_pos if po.status != "cancelled"]
        delivered_pos = [
            po
            for po in sup_pos
            if po.status == "delivered"
            and po.delay_days is not None
            and po.actual_delivery_date is not None
        ]

        delivered_count = len(delivered_pos)
        if delivered_count > 0:
            on_time_count = sum(1 for po in delivered_pos if po.delay_days <= 0)
            otif_count = sum(
                1
                for po in delivered_pos
                if po.delay_days <= 0 and po.quantity_received >= po.quantity_ordered
            )
            positive_delays = [float(max(0, po.delay_days)) for po in delivered_pos]
            transit_days = [
                float((po.actual_delivery_date - po.order_date).days)
                for po in delivered_pos
            ]
            total_received = sum(po.quantity_received for po in delivered_pos)
            total_defects = sum(po.defective_units for po in delivered_pos)

            on_time_rate_pct: float | None = round((on_time_count / delivered_count) * 100.0, 2)
            otif_pct: float | None = round((otif_count / delivered_count) * 100.0, 2)
            avg_delay_days: float | None = round(sum(positive_delays) / delivered_count, 2)
            lead_time_std_days: float | None = round(_sample_std(transit_days), 2)
            defect_rate_pct: float | None = (
                round((total_defects / total_received) * 100.0, 3)
                if total_received > 0
                else 0.0
            )
        else:
            on_time_rate_pct = None
            otif_pct = None
            avg_delay_days = None
            lead_time_std_days = None
            defect_rate_pct = None

        supplier_spend = sum(
            (po.quantity_ordered * po.unit_price) + po.freight_cost
            for po in non_cancelled_pos
        )
        spend_share_pct = (
            round((supplier_spend / total_portfolio_spend) * 100.0, 2)
            if total_portfolio_spend > 0
            else 0.0
        )

        # Single-source dependency analysis for this supplier
        sup_links = [lnk for lnk in links_by_supplier.get(sup.id, []) if lnk.is_qualified]
        supplied_mat_ids = {lnk.material_id for lnk in sup_links}
        single_source_mat_ids = [
            mat_id
            for mat_id in supplied_mat_ids
            if len(qualified_suppliers_per_material.get(mat_id, set())) == 1
        ]
        critical_single_source = sum(
            1
            for mat_id in single_source_mat_ids
            if materials_by_id.get(mat_id) is not None
            and materials_by_id[mat_id].criticality_tier == "critical"
        )
        single_source_exposure_pct = (
            round((len(single_source_mat_ids) / len(supplied_mat_ids)) * 100.0, 2)
            if supplied_mat_ids
            else 0.0
        )

        sup_events = events_by_supplier.get(sup.id, [])
        avg_event_sev = (
            round(sum(e.severity_score for e in sup_events) / len(sup_events), 2)
            if sup_events
            else 0.0
        )

        results.append(
            SupplierKPIs(
                supplier_id=sup.id,
                supplier_code=sup.supplier_code,
                supplier_name=sup.name,
                region=sup.region,
                country=sup.country,
                tier=sup.tier,
                category=sup.category,
                is_active=sup.is_active,
                financial_health_score=sup.financial_health_score,
                geopolitical_risk_index=sup.geopolitical_risk_index,
                esg_score=sup.esg_score,
                annual_capacity_units=sup.annual_capacity_units,
                capacity_utilization_pct=sup.capacity_utilization_pct,
                total_po_count=len(sup_pos),
                delivered_po_count=delivered_count,
                on_time_rate_pct=on_time_rate_pct,
                otif_pct=otif_pct,
                avg_delay_days=avg_delay_days,
                lead_time_std_days=lead_time_std_days,
                defect_rate_pct=defect_rate_pct,
                total_spend=round(supplier_spend, 2),
                spend_share_pct=spend_share_pct,
                supplied_material_count=len(supplied_mat_ids),
                single_source_material_count=len(single_source_mat_ids),
                critical_single_source_count=critical_single_source,
                single_source_exposure_pct=single_source_exposure_pct,
                direct_risk_event_count=len(sup_events),
                avg_risk_event_severity=avg_event_sev,
            )
        )

    return results
