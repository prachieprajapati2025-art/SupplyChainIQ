"""Idempotent database seeder and dataset statistics helpers for SupplyChainIQ."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from sqlalchemy import func, insert, select
from sqlalchemy.orm import Session

from src.data.generator import (
    DATASET_PROVENANCE,
    GeneratedDataset,
    generate_enterprise_dataset,
)
from src.db.models import (
    DemandHistory,
    Material,
    PurchaseOrder,
    RiskEvent,
    Supplier,
    SupplierMaterial,
)
from src.db.session import create_db_engine, create_session_factory, init_db, session_scope
from src.utils.config import get_settings


@dataclass(frozen=True)
class TableSeedCounts:
    """Inserted vs. skipped row counts for a single table."""

    inserted: int
    skipped: int


@dataclass(frozen=True)
class SeedSummary:
    """Summary of an idempotent database seed execution."""

    seed: int
    provenance: str
    suppliers: TableSeedCounts
    materials: TableSeedCounts
    supplier_materials: TableSeedCounts
    purchase_orders: TableSeedCounts
    demand_history: TableSeedCounts
    risk_events: TableSeedCounts

    @property
    def total_inserted(self) -> int:
        return (
            self.suppliers.inserted
            + self.materials.inserted
            + self.supplier_materials.inserted
            + self.purchase_orders.inserted
            + self.demand_history.inserted
            + self.risk_events.inserted
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _bulk_insert_chunks(
    session: Session,
    model: type[Any],
    rows: list[dict[str, Any]],
    batch_size: int,
) -> int:
    """Insert dictionaries in chunks for fast, portable SQLite & PostgreSQL loading."""
    if not rows:
        return 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        session.execute(insert(model), chunk)
    session.flush()
    return len(rows)


def seed_database(
    session: Session,
    seed: int | None = None,
    dataset: GeneratedDataset | None = None,
    batch_size: int = 500,
) -> SeedSummary:
    """Idempotently populate all six SupplyChainIQ tables with simulated enterprise data."""
    effective_seed = get_settings().random_seed if seed is None else seed
    data = dataset or generate_enterprise_dataset(seed=effective_seed)

    # 1. Suppliers
    existing_supplier_codes = set(session.execute(select(Supplier.supplier_code)).scalars())
    new_suppliers = [
        row for row in data.suppliers if row["supplier_code"] not in existing_supplier_codes
    ]
    sup_inserted = _bulk_insert_chunks(session, Supplier, new_suppliers, batch_size)
    sup_counts = TableSeedCounts(
        inserted=sup_inserted,
        skipped=len(data.suppliers) - sup_inserted,
    )

    supplier_id_by_code = dict(
        session.execute(select(Supplier.supplier_code, Supplier.id)).all()
    )

    # 2. Materials
    existing_skus = set(session.execute(select(Material.sku)).scalars())
    new_materials = [row for row in data.materials if row["sku"] not in existing_skus]
    mat_inserted = _bulk_insert_chunks(session, Material, new_materials, batch_size)
    mat_counts = TableSeedCounts(
        inserted=mat_inserted,
        skipped=len(data.materials) - mat_inserted,
    )

    material_id_by_sku = dict(session.execute(select(Material.sku, Material.id)).all())

    # 3. Supplier-Material sourcing links
    existing_links = set(
        session.execute(select(SupplierMaterial.supplier_id, SupplierMaterial.material_id)).all()
    )
    new_links: list[dict[str, Any]] = []
    for row in data.supplier_materials:
        sup_id = supplier_id_by_code[row["supplier_code"]]
        mat_id = material_id_by_sku[row["sku"]]
        if (sup_id, mat_id) not in existing_links:
            new_links.append(
                {
                    "supplier_id": sup_id,
                    "material_id": mat_id,
                    "unit_cost": row["unit_cost"],
                    "lead_time_days": row["lead_time_days"],
                    "min_order_qty": row["min_order_qty"],
                    "max_monthly_capacity": row["max_monthly_capacity"],
                    "allocation_share_pct": row["allocation_share_pct"],
                    "is_primary": row["is_primary"],
                    "is_qualified": row["is_qualified"],
                }
            )
    link_inserted = _bulk_insert_chunks(session, SupplierMaterial, new_links, batch_size)
    link_counts = TableSeedCounts(
        inserted=link_inserted,
        skipped=len(data.supplier_materials) - link_inserted,
    )

    # 4. Purchase Orders
    existing_po_numbers = set(session.execute(select(PurchaseOrder.po_number)).scalars())
    new_pos: list[dict[str, Any]] = []
    for row in data.purchase_orders:
        if row["po_number"] not in existing_po_numbers:
            new_pos.append(
                {
                    "po_number": row["po_number"],
                    "supplier_id": supplier_id_by_code[row["supplier_code"]],
                    "material_id": material_id_by_sku[row["sku"]],
                    "order_date": row["order_date"],
                    "promised_delivery_date": row["promised_delivery_date"],
                    "actual_delivery_date": row["actual_delivery_date"],
                    "quantity_ordered": row["quantity_ordered"],
                    "quantity_received": row["quantity_received"],
                    "defective_units": row["defective_units"],
                    "unit_price": row["unit_price"],
                    "freight_cost": row["freight_cost"],
                    "transport_mode": row["transport_mode"],
                    "port_congestion_index": row["port_congestion_index"],
                    "weather_severity_index": row["weather_severity_index"],
                    "status": row["status"],
                    "delay_days": row["delay_days"],
                }
            )
    po_inserted = _bulk_insert_chunks(session, PurchaseOrder, new_pos, batch_size)
    po_counts = TableSeedCounts(
        inserted=po_inserted,
        skipped=len(data.purchase_orders) - po_inserted,
    )

    # 5. Demand History
    existing_demand_keys = set(
        session.execute(
            select(
                DemandHistory.material_id,
                DemandHistory.period_date,
                DemandHistory.region,
            )
        ).all()
    )
    new_demand: list[dict[str, Any]] = []
    for row in data.demand_history:
        mat_id = material_id_by_sku[row["sku"]]
        key = (mat_id, row["period_date"], row["region"])
        if key not in existing_demand_keys:
            new_demand.append(
                {
                    "material_id": mat_id,
                    "period_date": row["period_date"],
                    "region": row["region"],
                    "actual_demand_units": row["actual_demand_units"],
                    "forecast_baseline_units": row["forecast_baseline_units"],
                    "unit_selling_price": row["unit_selling_price"],
                    "is_promotional_period": row["is_promotional_period"],
                }
            )
    demand_inserted = _bulk_insert_chunks(session, DemandHistory, new_demand, batch_size)
    demand_counts = TableSeedCounts(
        inserted=demand_inserted,
        skipped=len(data.demand_history) - demand_inserted,
    )

    # 6. Risk Events
    existing_event_codes = set(session.execute(select(RiskEvent.event_code)).scalars())
    new_events: list[dict[str, Any]] = []
    for row in data.risk_events:
        if row["event_code"] not in existing_event_codes:
            sup_code = row["supplier_code"]
            new_events.append(
                {
                    "event_code": row["event_code"],
                    "supplier_id": supplier_id_by_code[sup_code] if sup_code else None,
                    "region": row["region"],
                    "event_type": row["event_type"],
                    "severity_score": row["severity_score"],
                    "start_date": row["start_date"],
                    "duration_days": row["duration_days"],
                    "capacity_loss_pct": row["capacity_loss_pct"],
                    "lead_time_shock_days": row["lead_time_shock_days"],
                    "description": row["description"],
                    "is_simulated": row["is_simulated"],
                }
            )
    event_inserted = _bulk_insert_chunks(session, RiskEvent, new_events, batch_size)
    event_counts = TableSeedCounts(
        inserted=event_inserted,
        skipped=len(data.risk_events) - event_inserted,
    )

    return SeedSummary(
        seed=effective_seed,
        provenance=DATASET_PROVENANCE,
        suppliers=sup_counts,
        materials=mat_counts,
        supplier_materials=link_counts,
        purchase_orders=po_counts,
        demand_history=demand_counts,
        risk_events=event_counts,
    )


def get_dataset_statistics(session: Session) -> dict[str, Any]:
    """Return summary counts and operational quality metrics from the database."""
    suppliers_count = session.execute(select(func.count(Supplier.id))).scalar_one()
    materials_count = session.execute(select(func.count(Material.id))).scalar_one()
    links_count = session.execute(select(func.count(SupplierMaterial.id))).scalar_one()
    pos_count = session.execute(select(func.count(PurchaseOrder.id))).scalar_one()
    demand_count = session.execute(select(func.count(DemandHistory.id))).scalar_one()
    events_count = session.execute(select(func.count(RiskEvent.id))).scalar_one()

    # Single-source vs multi-source breakdown
    link_counts_per_mat = session.execute(
        select(
            SupplierMaterial.material_id,
            func.count(SupplierMaterial.id).label("sup_cnt"),
        ).group_by(SupplierMaterial.material_id)
    ).all()
    single_source_materials = sum(1 for _, cnt in link_counts_per_mat if cnt == 1)
    multi_source_materials = sum(1 for _, cnt in link_counts_per_mat if cnt > 1)

    delivered_total = session.execute(
        select(func.count(PurchaseOrder.id)).where(PurchaseOrder.status == "delivered")
    ).scalar_one()
    late_delivered = session.execute(
        select(func.count(PurchaseOrder.id)).where(
            PurchaseOrder.status == "delivered",
            PurchaseOrder.delay_days > 0,
        )
    ).scalar_one()
    on_time_rate_pct = (
        round(((delivered_total - late_delivered) / delivered_total) * 100.0, 2)
        if delivered_total
        else 0.0
    )

    avg_delay_by_mode = dict(
        session.execute(
            select(PurchaseOrder.transport_mode, func.avg(PurchaseOrder.delay_days))
            .where(PurchaseOrder.status == "delivered")
            .group_by(PurchaseOrder.transport_mode)
        ).all()
    )

    demand_months = session.execute(
        select(func.count(func.distinct(DemandHistory.period_date)))
    ).scalar_one()

    return {
        "provenance": DATASET_PROVENANCE,
        "table_counts": {
            "suppliers": suppliers_count,
            "materials": materials_count,
            "supplier_materials": links_count,
            "purchase_orders": pos_count,
            "demand_history": demand_count,
            "risk_events": events_count,
        },
        "sourcing_profile": {
            "single_source_materials": single_source_materials,
            "multi_source_materials": multi_source_materials,
        },
        "delivery_profile": {
            "delivered_orders": delivered_total,
            "late_orders": late_delivered,
            "on_time_rate_pct": on_time_rate_pct,
            "avg_delay_days_by_mode": {
                mode: round(float(val), 2) for mode, val in avg_delay_by_mode.items() if val is not None
            },
        },
        "demand_months_covered": demand_months,
    }


def seed_default_database(seed: int | None = None) -> tuple[SeedSummary, dict[str, Any]]:
    """Initialize configured database and idempotently seed simulated enterprise data."""
    engine = create_db_engine()
    try:
        init_db(engine)
        session_factory = create_session_factory(engine)
        with session_scope(session_factory) as session:
            summary = seed_database(session, seed=seed)
            stats = get_dataset_statistics(session)
        return summary, stats
    finally:
        engine.dispose()


if __name__ == "__main__":
    summary_out, stats_out = seed_default_database()
    print("Seed Summary:", summary_out.to_dict())
    print("Dataset Statistics:", stats_out)
