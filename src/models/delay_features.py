"""Anti-leakage pre-order feature engineering for delivery delay prediction.

Only attributes known at purchase-order placement time—plus strictly causal
historical signals observed strictly prior to ``order_date``—are permitted in
the model feature matrix. Post-outcome columns are explicitly blocked.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.db.models import (
    Material,
    PurchaseOrder,
    RiskEvent,
    Supplier,
    SupplierMaterial,
)


TARGET_COLUMN = "is_late"

# Post-outcome columns that must NEVER enter the feature matrix
FORBIDDEN_POST_OUTCOME_COLUMNS: frozenset[str] = frozenset(
    {
        "actual_delivery_date",
        "delay_days",
        "status",
        "quantity_received",
        "defective_units",
        "actual_transit_days",
        "shortage_qty",
        "defect_rate",
        "is_late",
    }
)

# Identifiers and raw dates kept in metadata only (never fed to ML estimators)
METADATA_ONLY_COLUMNS: frozenset[str] = frozenset(
    {
        "po_id",
        "po_number",
        "supplier_id",
        "material_id",
        "order_date",
        "promised_delivery_date",
    }
)

NUMERIC_FEATURES: tuple[str, ...] = (
    "promised_lead_time_days",
    "quantity_ordered",
    "unit_price",
    "freight_cost",
    "order_value",
    "freight_to_value_ratio",
    "port_congestion_index",
    "weather_severity_index",
    "order_month",
    "order_quarter",
    "is_peak_season",
    "supplier_tier",
    "financial_health_score",
    "geopolitical_risk_index",
    "esg_score",
    "capacity_utilization_pct",
    "annual_capacity_units",
    "payment_terms_days",
    "standard_unit_cost",
    "unit_margin_impact",
    "contract_lead_time_days",
    "min_order_qty",
    "max_monthly_capacity",
    "allocation_share_pct",
    "is_primary_supplier",
    "qty_to_capacity_ratio",
    "prior_supplier_delivered_count",
    "prior_supplier_late_rate",
    "active_risk_event_count_30d",
    "max_risk_event_severity_30d",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "transport_mode",
    "supplier_region",
    "supplier_country",
    "material_category",
    "criticality_tier",
)

ALLOWED_FEATURES: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass(frozen=True)
class DelayDataset:
    """Container holding strictly aligned features, binary target, and audit metadata."""

    X: pd.DataFrame
    y: pd.Series
    metadata: pd.DataFrame


def validate_no_leakage(feature_columns: Sequence[str]) -> None:
    """Raise ValueError if any post-outcome or non-allowlisted column is present."""
    col_set = set(feature_columns)
    forbidden_hits = sorted(col_set & FORBIDDEN_POST_OUTCOME_COLUMNS)
    if forbidden_hits:
        raise ValueError(
            f"Data leakage detected: post-outcome column(s) {forbidden_hits} "
            "cannot appear in the feature matrix."
        )

    metadata_hits = sorted(col_set & METADATA_ONLY_COLUMNS)
    if metadata_hits:
        raise ValueError(
            f"Identifier/raw-date column(s) {metadata_hits} must remain in metadata only."
        )

    unexpected = sorted(col_set - set(ALLOWED_FEATURES))
    if unexpected:
        raise ValueError(
            f"Feature(s) {unexpected} are not in ALLOWED_FEATURES allowlist."
        )


def _compute_point_in_time_supplier_history(
    df: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Compute prior delivered PO count and late rate using ONLY actual_delivery_date < order_date."""
    prior_counts = np.zeros(len(df), dtype=float)
    prior_late_rates = np.full(len(df), np.nan, dtype=float)

    # Pre-group delivered actuals by supplier_id for fast chronological lookup
    history_by_supplier: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for sup_id, grp in df.groupby("supplier_id", sort=False):
        actual_dates = grp["actual_delivery_date"].to_numpy(dtype="datetime64[D]")
        late_flags = (grp["delay_days"].to_numpy() > 0).astype(float)
        history_by_supplier[int(sup_id)] = (actual_dates, late_flags)

    order_dates = df["order_date"].to_numpy(dtype="datetime64[D]")
    supplier_ids = df["supplier_id"].to_numpy(dtype=int)

    for idx, (sup_id, ord_dt) in enumerate(zip(supplier_ids, order_dates)):
        actual_dates, late_flags = history_by_supplier[int(sup_id)]
        # Strict inequality ensures an in-flight PO whose actual_delivery_date >= ord_dt
        # cannot leak future delivery information.
        mask = actual_dates < ord_dt
        cnt = int(mask.sum())
        prior_counts[idx] = float(cnt)
        if cnt > 0:
            prior_late_rates[idx] = float(late_flags[mask].mean())

    return (
        pd.Series(prior_counts, index=df.index, name="prior_supplier_delivered_count"),
        pd.Series(prior_late_rates, index=df.index, name="prior_supplier_late_rate"),
    )


def _compute_point_in_time_risk_events(
    df: pd.DataFrame,
    risk_events_df: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Count/score RiskEvents active within [order_date - 30d, order_date] for supplier or region."""
    counts = np.zeros(len(df), dtype=float)
    max_severities = np.zeros(len(df), dtype=float)

    if risk_events_df.empty:
        return (
            pd.Series(counts, index=df.index, name="active_risk_event_count_30d"),
            pd.Series(max_severities, index=df.index, name="max_risk_event_severity_30d"),
        )

    evt_df = risk_events_df.copy()
    evt_df["start_date"] = pd.to_datetime(evt_df["start_date"]).dt.date

    supplier_events: dict[int, list[tuple[object, float]]] = {}
    regional_events: dict[str, list[tuple[object, float]]] = {}

    for row in evt_df.itertuples(index=False):
        entry = (row.start_date, float(row.severity_score))
        if pd.notna(row.supplier_id):
            supplier_events.setdefault(int(row.supplier_id), []).append(entry)
        else:
            regional_events.setdefault(str(row.region), []).append(entry)

    order_dates = pd.to_datetime(df["order_date"]).dt.date.tolist()
    sup_ids = df["supplier_id"].astype(int).tolist()
    sup_regions = df["supplier_region"].astype(str).tolist()

    for idx, (ord_dt, sup_id, reg) in enumerate(zip(order_dates, sup_ids, sup_regions)):
        window_start = ord_dt - timedelta(days=30)
        candidates = supplier_events.get(sup_id, []) + regional_events.get(reg, [])
        active_sevs = [
            sev for start_dt, sev in candidates if window_start <= start_dt <= ord_dt
        ]
        if active_sevs:
            counts[idx] = float(len(active_sevs))
            max_severities[idx] = float(max(active_sevs))

    return (
        pd.Series(counts, index=df.index, name="active_risk_event_count_30d"),
        pd.Series(max_severities, index=df.index, name="max_risk_event_severity_30d"),
    )


def build_delay_features_from_frames(
    po_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    materials_df: pd.DataFrame,
    links_df: pd.DataFrame,
    risk_events_df: pd.DataFrame,
) -> DelayDataset:
    """Build chronologically sorted, leakage-free delay prediction features from DataFrames."""
    if po_df.empty:
        raise ValueError("PurchaseOrder dataset is empty.")

    delivered = po_df.loc[
        (po_df["status"] == "delivered")
        & po_df["delay_days"].notna()
        & po_df["actual_delivery_date"].notna()
    ].copy()
    if delivered.empty:
        raise ValueError("No delivered purchase orders available for training.")

    delivered["order_date"] = pd.to_datetime(delivered["order_date"])
    delivered["promised_delivery_date"] = pd.to_datetime(
        delivered["promised_delivery_date"]
    )
    delivered["actual_delivery_date"] = pd.to_datetime(
        delivered["actual_delivery_date"]
    )
    delivered = delivered.sort_values(["order_date", "po_number"]).reset_index(
        drop=True
    )

    sup_renamed = suppliers_df.rename(
        columns={
            "id": "supplier_id",
            "tier": "supplier_tier",
            "region": "supplier_region",
            "country": "supplier_country",
        }
    )[
        [
            "supplier_id",
            "supplier_tier",
            "supplier_region",
            "supplier_country",
            "financial_health_score",
            "geopolitical_risk_index",
            "esg_score",
            "capacity_utilization_pct",
            "annual_capacity_units",
            "payment_terms_days",
        ]
    ]

    mat_renamed = materials_df.rename(
        columns={
            "id": "material_id",
            "category": "material_category",
        }
    )[
        [
            "material_id",
            "material_category",
            "criticality_tier",
            "standard_unit_cost",
            "unit_margin_impact",
        ]
    ]

    link_renamed = links_df.rename(
        columns={
            "lead_time_days": "contract_lead_time_days",
            "is_primary": "is_primary_supplier",
        }
    )[
        [
            "supplier_id",
            "material_id",
            "contract_lead_time_days",
            "min_order_qty",
            "max_monthly_capacity",
            "allocation_share_pct",
            "is_primary_supplier",
        ]
    ]

    merged = (
        delivered.merge(sup_renamed, on="supplier_id", how="left")
        .merge(mat_renamed, on="material_id", how="left")
        .merge(link_renamed, on=["supplier_id", "material_id"], how="left")
    )

    # Pre-order engineered features
    merged["promised_lead_time_days"] = (
        merged["promised_delivery_date"] - merged["order_date"]
    ).dt.days.astype(float)
    merged["order_value"] = merged["quantity_ordered"] * merged["unit_price"]
    merged["freight_to_value_ratio"] = np.where(
        merged["order_value"] > 0,
        merged["freight_cost"] / merged["order_value"],
        0.0,
    )
    merged["order_month"] = merged["order_date"].dt.month.astype(float)
    merged["order_quarter"] = merged["order_date"].dt.quarter.astype(float)
    merged["is_peak_season"] = merged["order_month"].isin([9.0, 10.0, 11.0]).astype(
        float
    )
    merged["is_primary_supplier"] = (
        merged["is_primary_supplier"].fillna(False).astype(float)
    )
    merged["qty_to_capacity_ratio"] = np.where(
        merged["max_monthly_capacity"].fillna(0) > 0,
        merged["quantity_ordered"] / merged["max_monthly_capacity"],
        np.nan,
    )

    prior_cnt, prior_late = _compute_point_in_time_supplier_history(merged)
    merged["prior_supplier_delivered_count"] = prior_cnt
    merged["prior_supplier_late_rate"] = prior_late

    evt_cnt, evt_sev = _compute_point_in_time_risk_events(merged, risk_events_df)
    merged["active_risk_event_count_30d"] = evt_cnt
    merged["max_risk_event_severity_30d"] = evt_sev

    y = (merged["delay_days"] > 0).astype(int)
    y.name = TARGET_COLUMN

    X = merged.loc[:, list(ALLOWED_FEATURES)].copy()
    validate_no_leakage(list(X.columns))

    metadata = merged.loc[
        :,
        ["po_number", "supplier_id", "material_id", "order_date", "promised_delivery_date"],
    ].copy()

    return DelayDataset(X=X, y=y, metadata=metadata)


def load_delay_dataset(session: Session) -> DelayDataset:
    """Query SQLAlchemy tables and construct the leakage-free delay modeling dataset."""
    po_rows = [
        {
            "id": r.id,
            "po_number": r.po_number,
            "supplier_id": r.supplier_id,
            "material_id": r.material_id,
            "order_date": r.order_date,
            "promised_delivery_date": r.promised_delivery_date,
            "actual_delivery_date": r.actual_delivery_date,
            "quantity_ordered": r.quantity_ordered,
            "unit_price": r.unit_price,
            "freight_cost": r.freight_cost,
            "transport_mode": r.transport_mode,
            "port_congestion_index": r.port_congestion_index,
            "weather_severity_index": r.weather_severity_index,
            "status": r.status,
            "delay_days": r.delay_days,
        }
        for r in session.execute(select(PurchaseOrder)).scalars()
    ]
    sup_rows = [
        {
            "id": s.id,
            "tier": s.tier,
            "region": s.region,
            "country": s.country,
            "financial_health_score": s.financial_health_score,
            "geopolitical_risk_index": s.geopolitical_risk_index,
            "esg_score": s.esg_score,
            "capacity_utilization_pct": s.capacity_utilization_pct,
            "annual_capacity_units": s.annual_capacity_units,
            "payment_terms_days": s.payment_terms_days,
        }
        for s in session.execute(select(Supplier)).scalars()
    ]
    mat_rows = [
        {
            "id": m.id,
            "category": m.category,
            "criticality_tier": m.criticality_tier,
            "standard_unit_cost": m.standard_unit_cost,
            "unit_margin_impact": m.unit_margin_impact,
        }
        for m in session.execute(select(Material)).scalars()
    ]
    link_rows = [
        {
            "supplier_id": sm.supplier_id,
            "material_id": sm.material_id,
            "lead_time_days": sm.lead_time_days,
            "min_order_qty": sm.min_order_qty,
            "max_monthly_capacity": sm.max_monthly_capacity,
            "allocation_share_pct": sm.allocation_share_pct,
            "is_primary": sm.is_primary,
        }
        for sm in session.execute(select(SupplierMaterial)).scalars()
    ]
    evt_rows = [
        {
            "supplier_id": e.supplier_id,
            "region": e.region,
            "start_date": e.start_date,
            "severity_score": e.severity_score,
        }
        for e in session.execute(select(RiskEvent)).scalars()
    ]

    return build_delay_features_from_frames(
        po_df=pd.DataFrame(po_rows),
        suppliers_df=pd.DataFrame(sup_rows),
        materials_df=pd.DataFrame(mat_rows),
        links_df=pd.DataFrame(link_rows),
        risk_events_df=pd.DataFrame(evt_rows),
    )
