"""Unit tests for SQLAlchemy 2.x ORM models, relationships, CRUD, and constraints."""

from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError

from src.db import (
    Base,
    DemandHistory,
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
def db_session_factory(tmp_path: Path):
    """Create an isolated file-backed SQLite database for each test."""
    db_file = tmp_path / "test_supplychainiq.db"
    engine = create_db_engine(database_url=f"sqlite:///{db_file.as_posix()}")
    init_db(engine)
    factory = create_session_factory(engine)
    try:
        yield factory
    finally:
        engine.dispose()


def _make_supplier(code: str = "SUP-001", name: str = "Apex Precision Ltd") -> Supplier:
    return Supplier(
        supplier_code=code,
        name=name,
        country="Taiwan",
        region="APAC",
        tier=1,
        category="Semiconductors",
        financial_health_score=84.5,
        geopolitical_risk_index=38.0,
        esg_score=79.0,
        annual_capacity_units=500_000,
        capacity_utilization_pct=76.0,
        payment_terms_days=45,
    )


def _make_material(sku: str = "SKU-MCU-100", name: str = "32-bit MCU") -> Material:
    return Material(
        sku=sku,
        name=name,
        category="Electronics",
        unit_of_measure="unit",
        criticality_tier="critical",
        standard_unit_cost=12.50,
        unit_margin_impact=48.00,
        safety_stock_units=5_000,
        reorder_point_units=12_000,
        target_service_level=0.98,
    )


def test_init_db_creates_all_six_tables(tmp_path: Path) -> None:
    """init_db creates all six core tables in SQLite."""
    db_file = tmp_path / "nested" / "schema.db"
    engine = create_db_engine(database_url=f"sqlite:///{db_file.as_posix()}")
    try:
        init_db(engine)
        table_names = set(inspect(engine).get_table_names())
        assert table_names == {
            "suppliers",
            "materials",
            "supplier_materials",
            "purchase_orders",
            "demand_history",
            "risk_events",
        }
        assert set(Base.metadata.tables.keys()) == table_names
    finally:
        engine.dispose()


def test_crud_and_relationships_across_all_models(db_session_factory) -> None:
    """Verify create, read, update, relationship traversal, and delete flows."""
    with session_scope(db_session_factory) as session:
        supplier = _make_supplier()
        material = _make_material()
        session.add_all([supplier, material])
        session.flush()

        sourcing_link = SupplierMaterial(
            supplier_id=supplier.id,
            material_id=material.id,
            unit_cost=11.90,
            lead_time_days=21,
            min_order_qty=500,
            max_monthly_capacity=40_000,
            allocation_share_pct=65.0,
            is_primary=True,
            is_qualified=True,
        )
        po = PurchaseOrder(
            po_number="PO-2026-0001",
            supplier_id=supplier.id,
            material_id=material.id,
            order_date=date(2026, 1, 5),
            promised_delivery_date=date(2026, 1, 26),
            actual_delivery_date=date(2026, 1, 30),
            quantity_ordered=10_000,
            quantity_received=9_950,
            defective_units=50,
            unit_price=11.90,
            freight_cost=1_450.0,
            transport_mode="ocean",
            port_congestion_index=62.5,
            weather_severity_index=24.0,
            status="delivered",
            delay_days=4,
        )
        demand = DemandHistory(
            material_id=material.id,
            period_date=date(2026, 1, 1),
            region="NAM",
            actual_demand_units=14_200,
            forecast_baseline_units=13_800,
            unit_selling_price=60.50,
            is_promotional_period=False,
        )
        risk_event = RiskEvent(
            event_code="EVT-2026-01",
            supplier_id=supplier.id,
            region="APAC",
            event_type="port_congestion",
            severity_score=72.0,
            start_date=date(2026, 1, 12),
            duration_days=9,
            capacity_loss_pct=25.0,
            lead_time_shock_days=6,
            description="Typhoon-driven berth congestion at Kaohsiung port.",
            is_simulated=False,
        )
        session.add_all([sourcing_link, po, demand, risk_event])

    # Read and traverse relationships in a fresh session
    with session_scope(db_session_factory) as session:
        loaded_supplier = session.execute(
            select(Supplier).where(Supplier.supplier_code == "SUP-001")
        ).scalar_one()
        assert len(loaded_supplier.supplier_materials) == 1
        assert loaded_supplier.supplier_materials[0].material.sku == "SKU-MCU-100"
        assert len(loaded_supplier.purchase_orders) == 1
        assert loaded_supplier.purchase_orders[0].delay_days == 4
        assert len(loaded_supplier.risk_events) == 1
        assert loaded_supplier.risk_events[0].event_type == "port_congestion"

        loaded_material = session.execute(
            select(Material).where(Material.sku == "SKU-MCU-100")
        ).scalar_one()
        assert len(loaded_material.demand_history) == 1
        assert loaded_material.demand_history[0].actual_demand_units == 14_200

        # Update
        loaded_supplier.capacity_utilization_pct = 82.0

    with session_scope(db_session_factory) as session:
        updated_supplier = session.execute(
            select(Supplier).where(Supplier.supplier_code == "SUP-001")
        ).scalar_one()
        assert updated_supplier.capacity_utilization_pct == 82.0

        # Delete a regional/demand record cleanly
        demand_row = session.execute(select(DemandHistory)).scalar_one()
        session.delete(demand_row)

    with session_scope(db_session_factory) as session:
        assert session.execute(select(DemandHistory)).scalars().all() == []


def test_foreign_key_constraints_enforced_in_sqlite(db_session_factory) -> None:
    """SQLite enforces foreign keys identically to PostgreSQL."""
    with pytest.raises(IntegrityError):
        with session_scope(db_session_factory) as session:
            orphan_po = PurchaseOrder(
                po_number="PO-ORPHAN-1",
                supplier_id=9999,
                material_id=9999,
                order_date=date(2026, 2, 1),
                promised_delivery_date=date(2026, 2, 10),
                quantity_ordered=100,
                unit_price=10.0,
            )
            session.add(orphan_po)


def test_unique_and_check_constraints_enforced(db_session_factory) -> None:
    """Verify unique pair constraints and domain check constraints reject invalid rows."""
    with session_scope(db_session_factory) as session:
        supplier = _make_supplier("SUP-002", "Nordic Alloys AB")
        material = _make_material("SKU-ALU-200", "Aerospace Aluminum Sheet")
        session.add_all([supplier, material])
        session.flush()
        supplier_id = supplier.id
        material_id = material.id

        session.add(
            SupplierMaterial(
                supplier_id=supplier_id,
                material_id=material_id,
                unit_cost=5.5,
                lead_time_days=14,
                min_order_qty=100,
                max_monthly_capacity=10_000,
            )
        )

    # Duplicate (supplier_id, material_id) violates UniqueConstraint
    with pytest.raises(IntegrityError):
        with session_scope(db_session_factory) as session:
            session.add(
                SupplierMaterial(
                    supplier_id=supplier_id,
                    material_id=material_id,
                    unit_cost=6.0,
                    lead_time_days=12,
                    min_order_qty=50,
                    max_monthly_capacity=5_000,
                )
            )

    # Invalid tier violates CheckConstraint
    with pytest.raises(IntegrityError):
        with session_scope(db_session_factory) as session:
            bad_supplier = _make_supplier("SUP-BAD", "Invalid Tier Vendor")
            bad_supplier.tier = 5
            session.add(bad_supplier)


def test_delete_rules_cascade_and_restrict(db_session_factory) -> None:
    """Verify CASCADE on SupplierMaterial, SET NULL on RiskEvent, RESTRICT on PurchaseOrder."""
    with session_scope(db_session_factory) as session:
        supplier = _make_supplier("SUP-003", "EuroLogistics GmbH")
        material = _make_material("SKU-SEN-300", "Pressure Sensor")
        session.add_all([supplier, material])
        session.flush()

        session.add(
            SupplierMaterial(
                supplier_id=supplier.id,
                material_id=material.id,
                unit_cost=25.0,
                lead_time_days=10,
                min_order_qty=20,
                max_monthly_capacity=2_000,
            )
        )
        session.add(
            RiskEvent(
                event_code="EVT-SETNULL-1",
                supplier_id=supplier.id,
                region="EMEA",
                event_type="labor_strike",
                severity_score=45.0,
                start_date=date(2026, 3, 1),
                duration_days=4,
                capacity_loss_pct=15.0,
            )
        )
        session.add(
            PurchaseOrder(
                po_number="PO-RESTRICT-1",
                supplier_id=supplier.id,
                material_id=material.id,
                order_date=date(2026, 3, 2),
                promised_delivery_date=date(2026, 3, 12),
                quantity_ordered=500,
                unit_price=25.0,
            )
        )

    # Deleting supplier with an existing PO is blocked by RESTRICT
    with pytest.raises(IntegrityError):
        with session_scope(db_session_factory) as session:
            sup = session.execute(
                select(Supplier).where(Supplier.supplier_code == "SUP-003")
            ).scalar_one()
            session.delete(sup)

    # After removing the PO, deleting supplier cascades SupplierMaterial and sets RiskEvent.supplier_id = None
    with session_scope(db_session_factory) as session:
        po = session.execute(
            select(PurchaseOrder).where(PurchaseOrder.po_number == "PO-RESTRICT-1")
        ).scalar_one()
        session.delete(po)

    with session_scope(db_session_factory) as session:
        sup = session.execute(
            select(Supplier).where(Supplier.supplier_code == "SUP-003")
        ).scalar_one()
        session.delete(sup)

    with session_scope(db_session_factory) as session:
        assert session.execute(select(SupplierMaterial)).scalars().all() == []
        event = session.execute(
            select(RiskEvent).where(RiskEvent.event_code == "EVT-SETNULL-1")
        ).scalar_one()
        assert event.supplier_id is None
