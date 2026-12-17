"""Data access and presentation helpers for the SupplyChainIQ Streamlit app."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st
from sqlalchemy import func, select

from src.analytics.kpis import compute_supplier_kpis
from src.analytics.risk_scoring import analyze_supplier_risk_portfolio
from src.db.models import DemandHistory, Material, PurchaseOrder, RiskEvent, Supplier
from src.db.session import create_db_engine, create_session_factory
from src.models.demand_features import load_demand_panel
from src.models.demand_forecasting import recursive_quantile_forecast
from src.simulation.disruption import simulate_disruption
from src.utils.config import PROJECT_ROOT
from src.data.seeder import seed_default_database

@st.cache_resource
def initialize_database():
    """Initialize and seed the database if it is empty."""
    seed_default_database()


@st.cache_resource
def get_engine():
    return create_db_engine()


@st.cache_resource
def get_session_factory():
    initialize_database()
    return create_session_factory(get_engine())


@st.cache_data(ttl=60, show_spinner=False)
def load_portfolio_snapshot() -> dict[str, Any]:
    """Load a short-lived, serializable dashboard snapshot from the database."""
    factory = get_session_factory()
    session = factory()
    try:
        suppliers = list(session.scalars(select(Supplier).order_by(Supplier.supplier_code)))
        materials = list(session.scalars(select(Material).order_by(Material.sku)))
        orders = list(session.scalars(select(PurchaseOrder)))
        events = list(session.scalars(select(RiskEvent).order_by(RiskEvent.start_date.desc())))
        risk = analyze_supplier_risk_portfolio(session, top_n=12)
        kpis = compute_supplier_kpis(session)
        demand_summary = session.execute(select(
            func.count(DemandHistory.id), func.min(DemandHistory.period_date),
            func.max(DemandHistory.period_date), func.count(func.distinct(DemandHistory.material_id)),
        )).one()
        regions = sorted({s.region for s in suppliers})
        return {
            "supplier_count": len(suppliers),
            "active_supplier_count": sum(s.is_active for s in suppliers),
            "material_count": len(materials),
            "orders": [{"supplier_id": po.supplier_id, "material_id": po.material_id,
                        "quantity_ordered": po.quantity_ordered, "quantity_received": po.quantity_received,
                        "unit_price": po.unit_price, "freight_cost": po.freight_cost,
                        "status": po.status, "delay_days": po.delay_days,
                        "order_date": po.order_date.isoformat(), "transport_mode": po.transport_mode}
                       for po in orders],
            "suppliers": [{"id": s.id, "code": s.supplier_code, "name": s.name,
                           "region": s.region, "country": s.country, "active": s.is_active,
                           "capacity": s.annual_capacity_units,
                           "utilization": s.capacity_utilization_pct}
                          for s in suppliers],
            "materials": [{"id": m.id, "sku": m.sku, "name": m.name,
                           "category": m.category, "criticality": m.criticality_tier,
                           "standard_cost": m.standard_unit_cost,
                           "reorder_point": m.reorder_point_units,
                           "safety_stock": m.safety_stock_units}
                          for m in materials],
            "kpis": [k.to_dict() for k in kpis],
            "risk_profiles": [p.to_dict() for p in risk.ranked_profiles],
            "risk_distribution": risk.tier_distribution,
            "risk_methodology": risk.methodology_note,
            "single_source": [x.to_dict() for x in risk.critical_single_source_materials],
            "high_utilization": [p.to_dict() for p in risk.high_utilization_suppliers],
            "events": [{"code": e.event_code, "region": e.region,
                        "type": e.event_type, "severity": e.severity_score,
                        "start_date": e.start_date.isoformat(), "duration": e.duration_days,
                        "simulated": e.is_simulated, "description": e.description or ""}
                       for e in events],
            "demand_rows": demand_summary[0] or 0,
            "demand_min_date": demand_summary[1].isoformat() if demand_summary[1] else None,
            "demand_max_date": demand_summary[2].isoformat() if demand_summary[2] else None,
            "demand_materials": demand_summary[3] or 0,
            "regions": regions,
            "provenance": "SIMULATED_ENTERPRISE_DATASET",
        }
    finally:
        session.close()


@lru_cache(maxsize=1)
def _load_demand_models() -> tuple[Any, Any, Any]:
    base = Path(PROJECT_ROOT) / "artifacts" / "models" / "demand"
    return tuple(joblib.load(base / name) for name in ("xgb_p10.joblib", "xgb_p50.joblib", "xgb_p90.joblib"))


@st.cache_data(ttl=3600, show_spinner=False)
def forecast_demand(horizon_months: int = 6) -> tuple[pd.DataFrame, str]:
    """Run the saved quantile models on current DB history, recursively."""
    session = get_session_factory()()
    try:
        panel = load_demand_panel(session)
    finally:
        session.close()
    history = panel.panel_df.copy()
    latest = history.sort_values("period_date").groupby(["material_id", "region"], as_index=False).tail(1)
    latest_date = pd.to_datetime(history["period_date"]).max()
    rows = []
    for step in range(1, horizon_months + 1):
        period = latest_date + pd.offsets.MonthBegin(step)
        month_rows = latest[["material_id", "sku", "region", "is_promotional_period",
                             "unit_selling_price", "material_category", "criticality_tier",
                             "standard_unit_cost"]].copy()
        month_rows["period_date"] = period
        rows.append(month_rows)
    exogenous = pd.concat(rows, ignore_index=True)
    p10, p50, p90 = _load_demand_models()
    forecasts, _ = recursive_quantile_forecast(
        exogenous, history, panel.origin_date, p10, p50, p90
    )
    return forecasts, "Saved quantile models trained on simulated DemandHistory; outputs are scenario forecasts, not validated real-world predictions."


def run_allocation(demand: dict[int, int], risk_weight: float):
    from src.optimization.allocation import optimize_supplier_allocation

    session = get_session_factory()()
    try:
        return optimize_supplier_allocation(session, demand, risk_weight=risk_weight)
    finally:
        session.close()


def run_disruption(**scenario):
    session = get_session_factory()()
    try:
        return simulate_disruption(session, **scenario)
    finally:
        session.close()

