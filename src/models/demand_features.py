"""Strictly lagged, leakage-free feature engineering for monthly SKU/region demand forecasting.

All autoregressive and rolling features are shifted by 1 month prior to rolling
aggregation so the target month's actual demand is never included.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.db.models import DemandHistory, Material


TARGET_DEMAND_COLUMN = "actual_demand_units"
BENCHMARK_ONLY_COLUMN = "forecast_baseline_units"

FORBIDDEN_DEMAND_COLUMNS: frozenset[str] = frozenset(
    {
        "actual_demand_units",
        "forecast_baseline_units",
        "period_date",
        "id",
    }
)

NUMERIC_DEMAND_FEATURES: tuple[str, ...] = (
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "rolling_3m_mean",
    "rolling_6m_mean",
    "rolling_3m_std",
    "time_index",
    "month",
    "quarter",
    "month_sin",
    "month_cos",
    "is_promotional_period",
    "unit_selling_price",
    "standard_unit_cost",
)

CATEGORICAL_DEMAND_FEATURES: tuple[str, ...] = (
    "material_id",
    "region",
    "material_category",
    "criticality_tier",
)

ALLOWED_DEMAND_FEATURES: tuple[str, ...] = (
    NUMERIC_DEMAND_FEATURES + CATEGORICAL_DEMAND_FEATURES
)

LAG_AND_ROLLING_FEATURES: tuple[str, ...] = (
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "rolling_3m_mean",
    "rolling_6m_mean",
    "rolling_3m_std",
)


@dataclass(frozen=True)
class DemandPanel:
    """Raw monthly SKU-region panel with catalog attributes and chronological origin."""

    panel_df: pd.DataFrame
    origin_date: pd.Timestamp


def validate_no_demand_leakage(feature_columns: Sequence[str]) -> None:
    """Ensure no target, benchmark-only, raw-date, or unlisted columns enter X."""
    col_set = set(feature_columns)
    forbidden = sorted(col_set & FORBIDDEN_DEMAND_COLUMNS)
    if forbidden:
        raise ValueError(
            f"Demand feature leakage detected: forbidden column(s) {forbidden} present."
        )
    unexpected = sorted(col_set - set(ALLOWED_DEMAND_FEATURES))
    if unexpected:
        raise ValueError(
            f"Feature(s) {unexpected} are not in ALLOWED_DEMAND_FEATURES allowlist."
        )


def compute_lag_and_rolling_from_history(
    history_values: Sequence[float],
) -> dict[str, float]:
    """Compute strictly past lag and rolling features from chronological values < t.

    history_values must contain strictly prior periods and NEVER include period t.
    """
    n = len(history_values)

    if n < 12:
        raise ValueError(
            f"Need at least 12 prior periods to compute lag_12, got {n}."
        )

    arr = np.asarray(history_values, dtype=float)
    last_3 = arr[-3:]
    last_6 = arr[-6:]

    return {
        "lag_1": float(arr[-1]),
        "lag_2": float(arr[-2]),
        "lag_3": float(arr[-3]),
        "lag_6": float(arr[-6]),
        "lag_12": float(arr[-12]),
        "rolling_3m_mean": float(np.mean(last_3)),
        "rolling_6m_mean": float(np.mean(last_6)),
        "rolling_3m_std": float(np.std(last_3, ddof=1)),
    }


def add_calendar_and_lag_features(
    panel_df: pd.DataFrame,
    origin_date: pd.Timestamp,
) -> pd.DataFrame:
    """Add trend, seasonal, and strictly shifted lag/rolling features per SKU-region."""
    df = panel_df.copy()
    df["period_date"] = pd.to_datetime(df["period_date"])
    df = df.sort_values(["material_id", "region", "period_date"]).reset_index(drop=True)

    # Trend and seasonal calendar features
    df["time_index"] = (
        (df["period_date"].dt.year - origin_date.year) * 12
        + (df["period_date"].dt.month - origin_date.month)
    ).astype(float)
    df["month"] = df["period_date"].dt.month.astype(float)
    df["quarter"] = df["period_date"].dt.quarter.astype(float)
    df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)
    df["is_promotional_period"] = df["is_promotional_period"].astype(float)
    df["material_id"] = df["material_id"].astype(str)

    # Strictly shifted lags and rolling aggregations within each (material_id, region) series
    grouped_demand = df.groupby(["material_id", "region"], sort=False)[TARGET_DEMAND_COLUMN]
    df["lag_1"] = grouped_demand.shift(1)
    df["lag_2"] = grouped_demand.shift(2)
    df["lag_3"] = grouped_demand.shift(3)
    df["lag_6"] = grouped_demand.shift(6)
    df["lag_12"] = grouped_demand.shift(12)
    shifted = grouped_demand.shift(1)
    df["rolling_3m_mean"] = (
        shifted.groupby([df["material_id"], df["region"]], sort=False)
        .rolling(window=3, min_periods=3)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )
    df["rolling_6m_mean"] = (
        shifted.groupby([df["material_id"], df["region"]], sort=False)
        .rolling(window=6, min_periods=6)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )
    df["rolling_3m_std"] = (
        shifted.groupby([df["material_id"], df["region"]], sort=False)
        .rolling(window=3, min_periods=3)
        .std(ddof=1)
        .reset_index(level=[0, 1], drop=True)
    )

    return df


def build_step_features_for_recursive_month(
    step_exogenous_df: pd.DataFrame,
    series_histories: dict[tuple[str, str], list[float]],
    origin_date: pd.Timestamp,
) -> pd.DataFrame:
    """Construct feature matrix for a future forecast month using ONLY prior history/P50 path."""
    df = step_exogenous_df.copy()
    df["period_date"] = pd.to_datetime(df["period_date"])
    df["material_id"] = df["material_id"].astype(str)

    df["time_index"] = (
        (df["period_date"].dt.year - origin_date.year) * 12
        + (df["period_date"].dt.month - origin_date.month)
    ).astype(float)
    df["month"] = df["period_date"].dt.month.astype(float)
    df["quarter"] = df["period_date"].dt.quarter.astype(float)
    df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)
    df["is_promotional_period"] = df["is_promotional_period"].astype(float)

    lag_rows = [
        compute_lag_and_rolling_from_history(series_histories[(str(row.material_id), str(row.region))])
        for row in df.itertuples(index=False)
    ]
    lag_df = pd.DataFrame(lag_rows, index=df.index)
    for col in LAG_AND_ROLLING_FEATURES:
        df[col] = lag_df[col]

    X_step = df.loc[:, list(ALLOWED_DEMAND_FEATURES)].copy()
    validate_no_demand_leakage(list(X_step.columns))
    return X_step


def build_demand_panel_from_frames(
    demand_df: pd.DataFrame,
    materials_df: pd.DataFrame,
) -> DemandPanel:
    """Join DemandHistory and Material frames into a chronologically sorted DemandPanel."""
    if demand_df.empty:
        raise ValueError("DemandHistory dataset is empty.")

    dem = demand_df.copy()
    dem["period_date"] = pd.to_datetime(dem["period_date"])

    mat = materials_df.rename(
        columns={
            "id": "material_id",
            "category": "material_category",
        }
    )[["material_id", "sku", "material_category", "criticality_tier", "standard_unit_cost"]]

    merged = dem.merge(mat, on="material_id", how="left")
    merged = merged.sort_values(["material_id", "region", "period_date"]).reset_index(
        drop=True
    )
    origin_date = pd.Timestamp(merged["period_date"].min())
    return DemandPanel(panel_df=merged, origin_date=origin_date)


def load_demand_panel(session: Session) -> DemandPanel:
    """Query DemandHistory and Material tables from the database into a DemandPanel."""
    demand_rows = [
        {
            "id": d.id,
            "material_id": d.material_id,
            "period_date": d.period_date,
            "region": d.region,
            "actual_demand_units": d.actual_demand_units,
            "forecast_baseline_units": d.forecast_baseline_units,
            "unit_selling_price": d.unit_selling_price,
            "is_promotional_period": d.is_promotional_period,
        }
        for d in session.execute(select(DemandHistory)).scalars()
    ]
    mat_rows = [
        {
            "id": m.id,
            "sku": m.sku,
            "category": m.category,
            "criticality_tier": m.criticality_tier,
            "standard_unit_cost": m.standard_unit_cost,
        }
        for m in session.execute(select(Material)).scalars()
    ]
    return build_demand_panel_from_frames(
        demand_df=pd.DataFrame(demand_rows),
        materials_df=pd.DataFrame(mat_rows),
    )
