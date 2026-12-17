"""MILP-based supplier allocation optimizer for SupplyChainIQ.

Uses SciPy HiGHS to minimize procurement cost and supplier risk
subject to demand, qualification, capacity, and MOQ constraints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.analytics.risk_scoring import score_all_suppliers
from src.db.models import Material, Supplier, SupplierMaterial


@dataclass(frozen=True)
class AllocationRow:
    material_id: int
    sku: str
    supplier_id: int
    supplier_code: str
    quantity: int
    unit_cost: float
    procurement_cost: float
    lead_time_days: int
    risk_score: float


@dataclass(frozen=True)
class AllocationResult:
    status: str
    objective_value: float
    total_demand: int
    total_allocated: int
    total_procurement_cost: float
    total_risk_penalty: float
    allocations: tuple[AllocationRow, ...]
    solver_message: str


@dataclass(frozen=True)
class _Decision:
    supplier_id: int
    material_id: int
    supplier_code: str
    sku: str
    unit_cost: float
    capacity: int
    supplier_monthly_capacity: float
    min_order_qty: int
    lead_time_days: int
    risk_score: float


def optimize_supplier_allocation(
    session: Session,
    demand_by_material: dict[int, int],
    scoring_mode: str = "v2_calibrated",
    risk_weight: float = 0.10,
    time_limit_seconds: float = 60.0,
) -> AllocationResult:
    """Find a minimum-cost, risk-adjusted supplier allocation.

    demand_by_material maps Material.id to required integer units.

    Risk penalty is a transparent cost-equivalent proxy:
        unit_cost * (risk_score / 100) * risk_weight

    This is a proof-of-concept objective, not a calibrated financial
    estimate of disruption losses.
    """
    if not demand_by_material:
        raise ValueError("demand_by_material cannot be empty.")

    if risk_weight < 0:
        raise ValueError("risk_weight cannot be negative.")

    if time_limit_seconds <= 0:
        raise ValueError("time_limit_seconds must be positive.")

    normalized_demand: dict[int, int] = {}

    for material_id, quantity in demand_by_material.items():
        if isinstance(quantity, bool) or not isinstance(quantity, (int, np.integer)):
            raise ValueError(
                f"Demand for material {material_id} must be an integer."
            )
        if quantity < 0:
            raise ValueError(
                f"Demand for material {material_id} cannot be negative."
            )
        normalized_demand[int(material_id)] = int(quantity)

    material_ids = sorted(normalized_demand)

    materials = {
        material.id: material
        for material in session.scalars(
            select(Material).where(Material.id.in_(material_ids))
        ).all()
    }

    missing = set(material_ids) - set(materials)
    if missing:
        raise ValueError(f"Unknown material IDs: {sorted(missing)}")

    supplier_risks = {
        profile.kpis.supplier_id: float(profile.composite_risk_score)
        for profile in score_all_suppliers(
            session, scoring_mode=scoring_mode
        )
    }

    links = session.scalars(
        select(SupplierMaterial)
        .join(Supplier, Supplier.id == SupplierMaterial.supplier_id)
        .where(
            SupplierMaterial.material_id.in_(material_ids),
            SupplierMaterial.is_qualified.is_(True),
            Supplier.is_active.is_(True),
        )
        .order_by(SupplierMaterial.material_id, SupplierMaterial.supplier_id)
    ).all()

    decisions: list[_Decision] = []

    for link in links:
        supplier = session.get(Supplier, link.supplier_id)
        material = materials[link.material_id]

        if supplier is None:
            continue

        capacity = int(link.max_monthly_capacity)
        min_qty = int(link.min_order_qty)

        if capacity <= 0 or min_qty <= 0:
            continue

        decisions.append(
            _Decision(
                supplier_id=supplier.id,
                material_id=material.id,
                supplier_code=supplier.supplier_code,
                sku=material.sku,
                unit_cost=float(link.unit_cost),
                capacity=capacity,
supplier_monthly_capacity=max(
    0.0,
    (
        float(supplier.annual_capacity_units) / 12.0
    ) * (
        1.0 - float(supplier.capacity_utilization_pct) / 100.0
    ),
),
min_order_qty=min_qty,
                lead_time_days=int(link.lead_time_days),
                risk_score=supplier_risks.get(supplier.id, 50.0),
            )
        )

    decisions.sort(key=lambda d: (d.material_id, d.supplier_id))

    if not decisions:
        raise ValueError("No qualified active supplier links found.")

    # Each supplier-material pair has:
    # q = integer allocated quantity
    # y = binary indicator that supplier is selected.
    n = len(decisions)
    variable_count = 2 * n

    objective = np.zeros(variable_count, dtype=float)
    integrality = np.zeros(variable_count, dtype=int)

    lower_bounds = np.zeros(variable_count, dtype=float)
    upper_bounds = np.zeros(variable_count, dtype=float)

    for i, decision in enumerate(decisions):
        risk_adjusted_unit_cost = (
            decision.unit_cost
            * (1.0 + risk_weight * decision.risk_score / 100.0)
        )

        objective[i] = risk_adjusted_unit_cost
        objective[n + i] = 0.0

        integrality[i] = 1
        integrality[n + i] = 1

        upper_bounds[i] = decision.capacity
        upper_bounds[n + i] = 1.0

    constraint_rows: list[np.ndarray] = []
    constraint_lower: list[float] = []
    constraint_upper: list[float] = []

    # Exact demand satisfaction for each material.
    for material_id, demand in normalized_demand.items():
        row = np.zeros(variable_count)

        for i, decision in enumerate(decisions):
            if decision.material_id == material_id:
                row[i] = 1.0

        if not np.any(row):
            if demand > 0:
                raise ValueError(
                    f"No qualified supplier for material {material_id}."
                )
            continue

        constraint_rows.append(row)
        constraint_lower.append(float(demand))
        constraint_upper.append(float(demand))

    # Quantity must be zero unless its binary selection variable is 1.
    # When selected, quantity must meet MOQ.
    for i, decision in enumerate(decisions):
        upper_row = np.zeros(variable_count)
        upper_row[i] = 1.0
        upper_row[n + i] = -float(decision.capacity)

        constraint_rows.append(upper_row)
        constraint_lower.append(-np.inf)
        constraint_upper.append(0.0)

        lower_row = np.zeros(variable_count)
        lower_row[i] = 1.0
        lower_row[n + i] = -float(decision.min_order_qty)

        constraint_rows.append(lower_row)
        constraint_lower.append(0.0)
        constraint_upper.append(np.inf)
# Shared monthly capacity across all materials per supplier.
    supplier_groups: dict[int, list[int]] = {}

    for i, decision in enumerate(decisions):
        supplier_groups.setdefault(
            decision.supplier_id, []
        ).append(i)

    for supplier_id, indices in supplier_groups.items():
        row = np.zeros(variable_count)

        for i in indices:
            row[i] = 1.0

        shared_capacity = decisions[indices[0]].supplier_monthly_capacity

        constraint_rows.append(row)
        constraint_lower.append(-np.inf)
        constraint_upper.append(shared_capacity)
    matrix = np.vstack(constraint_rows)

    constraints = LinearConstraint(
        matrix,
        np.asarray(constraint_lower),
        np.asarray(constraint_upper),
    )

    result = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(lower_bounds, upper_bounds),
        constraints=constraints,
        options={
            "time_limit": float(time_limit_seconds),
            "presolve": True,
        },
    )

    if result.x is None:
        raise RuntimeError(
            f"Optimization failed: {result.message}"
        )

    if result.status != 0:
        raise RuntimeError(
            "Optimization did not prove optimality: "
            f"{result.message}"
        )

    allocations: list[AllocationRow] = []

    for i, decision in enumerate(decisions):
        quantity = int(round(result.x[i]))

        if quantity <= 0:
            continue

        allocations.append(
            AllocationRow(
                material_id=decision.material_id,
                sku=decision.sku,
                supplier_id=decision.supplier_id,
                supplier_code=decision.supplier_code,
                quantity=quantity,
                unit_cost=decision.unit_cost,
                procurement_cost=quantity * decision.unit_cost,
                lead_time_days=decision.lead_time_days,
                risk_score=decision.risk_score,
            )
        )

    allocations.sort(key=lambda row: (row.material_id, row.supplier_id))

    total_demand = sum(normalized_demand.values())
    total_allocated = sum(row.quantity for row in allocations)
    procurement_cost = sum(row.procurement_cost for row in allocations)

    risk_penalty = sum(
        row.quantity
        * row.unit_cost
        * (row.risk_score / 100.0)
        * risk_weight
        for row in allocations
    )

    if total_allocated != total_demand:
        raise RuntimeError(
            "Allocation verification failed: allocated quantity "
            "does not match total demand."
        )

    return AllocationResult(
        status="optimal",
        objective_value=float(result.fun),
        total_demand=total_demand,
        total_allocated=total_allocated,
        total_procurement_cost=procurement_cost,
        total_risk_penalty=risk_penalty,
        allocations=tuple(allocations),
        solver_message=str(result.message),
    )