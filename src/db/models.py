"""Core SQLAlchemy 2.x ORM models for SupplyChainIQ (SQLite & PostgreSQL portable)."""

from __future__ import annotations

from datetime import date, datetime, timezone

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.base import Base


def _utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Supplier(Base):
    """Approved or candidate vendor entity with risk and capacity attributes."""

    __tablename__ = "suppliers"
    __table_args__ = (
        CheckConstraint("tier IN (1, 2, 3)", name="valid_tier"),
        CheckConstraint(
            "financial_health_score >= 0 AND financial_health_score <= 100",
            name="financial_health_range",
        ),
        CheckConstraint(
            "geopolitical_risk_index >= 0 AND geopolitical_risk_index <= 100",
            name="geopolitical_risk_range",
        ),
        CheckConstraint(
            "esg_score >= 0 AND esg_score <= 100",
            name="esg_score_range",
        ),
        CheckConstraint("annual_capacity_units > 0", name="positive_annual_capacity"),
        CheckConstraint(
            "capacity_utilization_pct >= 0 AND capacity_utilization_pct <= 100",
            name="utilization_pct_range",
        ),
        CheckConstraint("payment_terms_days >= 0", name="non_negative_payment_terms"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    supplier_code: Mapped[str] = mapped_column(
        String(32), unique=True, index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    country: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    region: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    tier: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    category: Mapped[str] = mapped_column(String(80), nullable=False)

    financial_health_score: Mapped[float] = mapped_column(Float, nullable=False)
    geopolitical_risk_index: Mapped[float] = mapped_column(Float, nullable=False)
    esg_score: Mapped[float] = mapped_column(Float, nullable=False)
    annual_capacity_units: Mapped[int] = mapped_column(Integer, nullable=False)
    capacity_utilization_pct: Mapped[float] = mapped_column(
        Float, default=70.0, nullable=False
    )
    payment_terms_days: Mapped[int] = mapped_column(Integer, default=30, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )

    supplier_materials: Mapped[list[SupplierMaterial]] = relationship(
        back_populates="supplier",
        cascade="all, delete-orphan",
    )
    purchase_orders: Mapped[list[PurchaseOrder]] = relationship(
        back_populates="supplier",
    )
    risk_events: Mapped[list[RiskEvent]] = relationship(
        back_populates="supplier",
    )

    def __repr__(self) -> str:
        return f"<Supplier(id={self.id}, code={self.supplier_code!r}, name={self.name!r})>"


class Material(Base):
    """Raw material, component, or SKU tracked across procurement and demand."""

    __tablename__ = "materials"
    __table_args__ = (
        CheckConstraint(
            "criticality_tier IN ('critical', 'high', 'medium', 'low')",
            name="valid_criticality_tier",
        ),
        CheckConstraint("standard_unit_cost >= 0", name="non_negative_standard_cost"),
        CheckConstraint("unit_margin_impact >= 0", name="non_negative_margin_impact"),
        CheckConstraint("safety_stock_units >= 0", name="non_negative_safety_stock"),
        CheckConstraint("reorder_point_units >= 0", name="non_negative_reorder_point"),
        CheckConstraint(
            "target_service_level > 0 AND target_service_level <= 1.0",
            name="valid_service_level",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sku: Mapped[str] = mapped_column(String(40), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    category: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    unit_of_measure: Mapped[str] = mapped_column(
        String(20), default="unit", nullable=False
    )
    criticality_tier: Mapped[str] = mapped_column(
        String(20), default="medium", nullable=False
    )

    standard_unit_cost: Mapped[float] = mapped_column(Float, nullable=False)
    unit_margin_impact: Mapped[float] = mapped_column(Float, nullable=False)
    safety_stock_units: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    reorder_point_units: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    target_service_level: Mapped[float] = mapped_column(
        Float, default=0.95, nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    supplier_materials: Mapped[list[SupplierMaterial]] = relationship(
        back_populates="material",
        cascade="all, delete-orphan",
    )
    purchase_orders: Mapped[list[PurchaseOrder]] = relationship(
        back_populates="material",
    )
    demand_history: Mapped[list[DemandHistory]] = relationship(
        back_populates="material",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<Material(id={self.id}, sku={self.sku!r}, name={self.name!r})>"


class SupplierMaterial(Base):
    """Qualified sourcing link with unit cost, lead time, MOQ, and capacity limits."""

    __tablename__ = "supplier_materials"
    __table_args__ = (
        UniqueConstraint("supplier_id", "material_id", name="supplier_material_pair"),
        CheckConstraint("unit_cost > 0", name="positive_unit_cost"),
        CheckConstraint("lead_time_days > 0", name="positive_lead_time"),
        CheckConstraint("min_order_qty >= 1", name="min_order_qty_at_least_one"),
        CheckConstraint("max_monthly_capacity > 0", name="positive_monthly_capacity"),
        CheckConstraint(
            "max_monthly_capacity >= min_order_qty",
            name="capacity_covers_moq",
        ),
        CheckConstraint(
            "allocation_share_pct >= 0 AND allocation_share_pct <= 100",
            name="allocation_share_range",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    supplier_id: Mapped[int] = mapped_column(
        ForeignKey("suppliers.id", ondelete="CASCADE"), index=True, nullable=False
    )
    material_id: Mapped[int] = mapped_column(
        ForeignKey("materials.id", ondelete="CASCADE"), index=True, nullable=False
    )

    unit_cost: Mapped[float] = mapped_column(Float, nullable=False)
    lead_time_days: Mapped[int] = mapped_column(Integer, nullable=False)
    min_order_qty: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    max_monthly_capacity: Mapped[int] = mapped_column(Integer, nullable=False)
    allocation_share_pct: Mapped[float] = mapped_column(
        Float, default=0.0, nullable=False
    )
    is_primary: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_qualified: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    supplier: Mapped[Supplier] = relationship(back_populates="supplier_materials")
    material: Mapped[Material] = relationship(back_populates="supplier_materials")

    def __repr__(self) -> str:
        return (
            f"<SupplierMaterial(supplier_id={self.supplier_id}, "
            f"material_id={self.material_id}, unit_cost={self.unit_cost})>"
        )


class PurchaseOrder(Base):
    """Historical and open procurement orders used for OTIF KPIs and ML delay models."""

    __tablename__ = "purchase_orders"
    __table_args__ = (
        CheckConstraint("quantity_ordered > 0", name="positive_quantity_ordered"),
        CheckConstraint("quantity_received >= 0", name="non_negative_quantity_received"),
        CheckConstraint("defective_units >= 0", name="non_negative_defective_units"),
        CheckConstraint("unit_price >= 0", name="non_negative_unit_price"),
        CheckConstraint("freight_cost >= 0", name="non_negative_freight_cost"),
        CheckConstraint(
            "transport_mode IN ('ocean', 'air', 'rail', 'road')",
            name="valid_transport_mode",
        ),
        CheckConstraint(
            "port_congestion_index >= 0 AND port_congestion_index <= 100",
            name="port_congestion_range",
        ),
        CheckConstraint(
            "weather_severity_index >= 0 AND weather_severity_index <= 100",
            name="weather_severity_range",
        ),
        CheckConstraint(
            "status IN ('open', 'in_transit', 'delivered', 'cancelled')",
            name="valid_po_status",
        ),
        CheckConstraint(
            "promised_delivery_date >= order_date",
            name="promised_after_order_date",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    po_number: Mapped[str] = mapped_column(
        String(40), unique=True, index=True, nullable=False
    )
    supplier_id: Mapped[int] = mapped_column(
        ForeignKey("suppliers.id", ondelete="RESTRICT"), index=True, nullable=False
    )
    material_id: Mapped[int] = mapped_column(
        ForeignKey("materials.id", ondelete="RESTRICT"), index=True, nullable=False
    )

    order_date: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    promised_delivery_date: Mapped[date] = mapped_column(Date, nullable=False)
    actual_delivery_date: Mapped[date | None] = mapped_column(Date, nullable=True)

    quantity_ordered: Mapped[int] = mapped_column(Integer, nullable=False)
    quantity_received: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    defective_units: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    unit_price: Mapped[float] = mapped_column(Float, nullable=False)
    freight_cost: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    transport_mode: Mapped[str] = mapped_column(
        String(20), default="ocean", nullable=False
    )
    port_congestion_index: Mapped[float] = mapped_column(
        Float, default=0.0, nullable=False
    )
    weather_severity_index: Mapped[float] = mapped_column(
        Float, default=0.0, nullable=False
    )
    status: Mapped[str] = mapped_column(
        String(20), default="delivered", nullable=False
    )
    delay_days: Mapped[int | None] = mapped_column(Integer, nullable=True)

    supplier: Mapped[Supplier] = relationship(back_populates="purchase_orders")
    material: Mapped[Material] = relationship(back_populates="purchase_orders")

    def __repr__(self) -> str:
        return f"<PurchaseOrder(id={self.id}, po_number={self.po_number!r}, status={self.status!r})>"


class DemandHistory(Base):
    """Historical SKU demand by period and region for time-series forecasting."""

    __tablename__ = "demand_history"
    __table_args__ = (
        UniqueConstraint(
            "material_id",
            "period_date",
            "region",
            name="material_period_region",
        ),
        CheckConstraint("actual_demand_units >= 0", name="non_negative_actual_demand"),
        CheckConstraint(
            "forecast_baseline_units IS NULL OR forecast_baseline_units >= 0",
            name="non_negative_forecast_baseline",
        ),
        CheckConstraint("unit_selling_price >= 0", name="non_negative_selling_price"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    material_id: Mapped[int] = mapped_column(
        ForeignKey("materials.id", ondelete="CASCADE"), index=True, nullable=False
    )
    period_date: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    region: Mapped[str] = mapped_column(String(80), index=True, nullable=False)

    actual_demand_units: Mapped[int] = mapped_column(Integer, nullable=False)
    forecast_baseline_units: Mapped[int | None] = mapped_column(Integer, nullable=True)
    unit_selling_price: Mapped[float] = mapped_column(Float, nullable=False)
    is_promotional_period: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )

    material: Mapped[Material] = relationship(back_populates="demand_history")

    def __repr__(self) -> str:
        return (
            f"<DemandHistory(material_id={self.material_id}, "
            f"period_date={self.period_date}, region={self.region!r})>"
        )


class RiskEvent(Base):
    """Observed or simulated disruption events affecting suppliers or regions."""

    __tablename__ = "risk_events"
    __table_args__ = (
        CheckConstraint(
            "severity_score >= 0 AND severity_score <= 100",
            name="severity_score_range",
        ),
        CheckConstraint("duration_days >= 1", name="positive_duration_days"),
        CheckConstraint(
            "capacity_loss_pct >= 0 AND capacity_loss_pct <= 100",
            name="capacity_loss_pct_range",
        ),
        CheckConstraint("lead_time_shock_days >= 0", name="non_negative_shock_days"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_code: Mapped[str] = mapped_column(
        String(40), unique=True, index=True, nullable=False
    )
    supplier_id: Mapped[int | None] = mapped_column(
        ForeignKey("suppliers.id", ondelete="SET NULL"), index=True, nullable=True
    )
    region: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    event_type: Mapped[str] = mapped_column(String(50), index=True, nullable=False)

    severity_score: Mapped[float] = mapped_column(Float, nullable=False)
    start_date: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    duration_days: Mapped[int] = mapped_column(Integer, nullable=False)
    capacity_loss_pct: Mapped[float] = mapped_column(Float, nullable=False)
    lead_time_shock_days: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    supplier: Mapped[Supplier | None] = relationship(back_populates="risk_events")

    def __repr__(self) -> str:
        return f"<RiskEvent(id={self.id}, code={self.event_code!r}, type={self.event_type!r})>"
