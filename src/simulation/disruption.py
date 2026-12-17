"""Transparent what-if analysis for supplier disruption scenarios.

This module calculates capacity and sourcing exposure from current database
records. It is a deterministic scenario calculator, not a probability model or
financial-loss forecast.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.db.models import Material, Supplier, SupplierMaterial


@dataclass(frozen=True)
class DisruptionImpact:
    supplier_code: str
    supplier_name: str
    region: str
    material_count: int
    critical_material_count: int
    monthly_capacity_before: float
    monthly_capacity_after: float
    monthly_capacity_at_risk: float
    lead_time_before_days: float
    lead_time_after_days: float
    sourcing_links_affected: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DisruptionScenario:
    capacity_loss_pct: float
    lead_time_shock_days: int
    affected_supplier_count: int
    monthly_capacity_at_risk: float
    impacted_material_count: int
    critical_material_count: int
    impacts: tuple[DisruptionImpact, ...]
    assumptions: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def simulate_disruption(
    session: Session,
    *,
    capacity_loss_pct: float,
    lead_time_shock_days: int,
    supplier_id: int | None = None,
    region: str | None = None,
) -> DisruptionScenario:
    """Estimate supplier capacity and lead-time exposure under a scenario.

    Affected qualified, active supplier-material links are selected by supplier
    or region (or across the portfolio when neither is supplied). Capacity loss
    is applied uniformly to each supplier's estimated unused monthly capacity.
    """
    if not 0 <= capacity_loss_pct <= 100:
        raise ValueError("capacity_loss_pct must be between 0 and 100.")
    if lead_time_shock_days < 0:
        raise ValueError("lead_time_shock_days cannot be negative.")

    suppliers_query = select(Supplier).where(Supplier.is_active.is_(True))
    if supplier_id is not None:
        suppliers_query = suppliers_query.where(Supplier.id == supplier_id)
    elif region:
        suppliers_query = suppliers_query.where(Supplier.region == region)
    suppliers = list(session.scalars(suppliers_query.order_by(Supplier.supplier_code)))

    impacts: list[DisruptionImpact] = []
    impacted_material_ids: set[int] = set()
    critical_material_ids: set[int] = set()
    total_at_risk = 0.0
    for supplier in suppliers:
        links = list(session.scalars(
            select(SupplierMaterial).where(
                SupplierMaterial.supplier_id == supplier.id,
                SupplierMaterial.is_qualified.is_(True),
            )
        ))
        material_ids = {link.material_id for link in links}
        materials = {
            material.id: material
            for material in session.scalars(select(Material).where(Material.id.in_(material_ids)))
        } if material_ids else {}
        current_capacity = max(
            0.0,
            supplier.annual_capacity_units / 12.0
            * (1.0 - supplier.capacity_utilization_pct / 100.0),
        )
        at_risk = current_capacity * capacity_loss_pct / 100.0
        affected_critical = {
            mid for mid, material in materials.items()
            if material.criticality_tier in {"critical", "high"}
        }
        lead_times = [link.lead_time_days for link in links]
        impacted_material_ids.update(material_ids)
        critical_material_ids.update(affected_critical)
        total_at_risk += at_risk
        impacts.append(DisruptionImpact(
            supplier_code=supplier.supplier_code,
            supplier_name=supplier.name,
            region=supplier.region,
            material_count=len(material_ids),
            critical_material_count=len(affected_critical),
            monthly_capacity_before=round(current_capacity, 1),
            monthly_capacity_after=round(current_capacity - at_risk, 1),
            monthly_capacity_at_risk=round(at_risk, 1),
            lead_time_before_days=round(sum(lead_times) / len(lead_times), 1) if lead_times else 0.0,
            lead_time_after_days=round(sum(lead_times) / len(lead_times) + lead_time_shock_days, 1) if lead_times else float(lead_time_shock_days),
            sourcing_links_affected=len(links),
        ))

    return DisruptionScenario(
        capacity_loss_pct=float(capacity_loss_pct),
        lead_time_shock_days=int(lead_time_shock_days),
        affected_supplier_count=len(impacts),
        monthly_capacity_at_risk=round(total_at_risk, 1),
        impacted_material_count=len(impacted_material_ids),
        critical_material_count=len(critical_material_ids),
        impacts=tuple(impacts),
        assumptions=(
            "Applies the selected capacity loss uniformly to estimated unused supplier monthly capacity.",
            "Counts qualified material links as exposed; it does not net alternate-source capacity.",
            "Adds the selected lead-time shock uniformly to average qualified-link lead time.",
            "Does not estimate event likelihood, service impact, or monetary loss.",
        ),
    )
