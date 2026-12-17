"""Deterministic synthetic enterprise supply chain data generator.

All generated entities and events represent simulated portfolio data for
SupplyChainIQ and are explicitly labelled as simulated (not real company data).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np


DATASET_PROVENANCE = (
    "SIMULATED_ENTERPRISE_DATASET: Synthetic supply chain data generated for "
    "SupplyChainIQ portfolio analytics, risk modeling, simulation, and optimization."
)

REGIONS: tuple[str, ...] = ("APAC", "EMEA", "NAM", "LATAM")

REGION_COUNTRIES: dict[str, tuple[str, ...]] = {
    "APAC": ("Taiwan", "South Korea", "Japan", "Vietnam", "India", "Malaysia"),
    "EMEA": ("Germany", "Netherlands", "Poland", "United Kingdom", "Czechia"),
    "NAM": ("United States", "Mexico", "Canada"),
    "LATAM": ("Brazil", "Chile", "Colombia"),
}

# Regional baseline geopolitical risk (mean, std) used to create realistic variation
REGION_GEO_RISK: dict[str, tuple[float, float]] = {
    "APAC": (46.0, 14.0),
    "EMEA": (28.0, 10.0),
    "NAM": (22.0, 8.0),
    "LATAM": (44.0, 12.0),
}

CATEGORIES: tuple[str, ...] = (
    "Semiconductors",
    "Precision Mechanics",
    "Power & Thermal",
    "PCB & Interconnects",
    "Specialty Chemicals",
    "Packaging & Logistics",
)

SUPPLIER_PREFIXES: tuple[str, ...] = (
    "Apex",
    "Vanguard",
    "Meridian",
    "Atlas",
    "Helios",
    "Solstice",
    "Kestrel",
    "Titan",
    "Veridian",
    "Cobalt",
    "Aether",
    "Orion",
    "Stratos",
    "Vertex",
    "Keystone",
    "Pinnacle",
    "Zenith",
    "Beacon",
    "Summit",
    "Caspian",
    "Nordic",
    "Pacific",
    "Vector",
    "Quantum",
    "Horizon",
)

SUPPLIER_SUFFIXES: tuple[str, ...] = (
    "MicroSystems",
    "Precision Corp",
    "Industrial",
    "Components",
    "Materials",
    "Manufacturing",
    "Technologies",
    "Assemblies",
)

MATERIAL_TEMPLATES: dict[str, tuple[str, ...]] = {
    "Semiconductors": (
        "32-bit Automotive MCU",
        "Power Management IC",
        "CAN Bus Transceiver",
        "Industrial FPGA Module",
        "High-Side Gate Driver",
        "MEMS Pressure Sensor",
    ),
    "Precision Mechanics": (
        "CNC Aluminum Housing",
        "Titanium Shaft Assembly",
        "Sealed Ball Bearing",
        "Micro Gear Reducer",
        "Stainless Valve Manifold",
        "Die-Cast Heat Frame",
    ),
    "Power & Thermal": (
        "Lithium-Ion Cell Pack",
        "DC-DC Buck Converter",
        "Vapor Chamber Cooler",
        "Toroidal Power Inductor",
        "Solid-State Relay Module",
        "Thermal Interface Pad",
    ),
    "PCB & Interconnects": (
        "12-Layer Rigid-Flex PCB",
        "High-Speed Board Connector",
        "Shielded Wire Harness",
        "RF Coaxial Assembly",
        "Terminal Block Header",
        "Gold-Plated Busbar",
    ),
    "Specialty Chemicals": (
        "Conformal Coating Resin",
        "Lead-Free Solder Paste",
        "Dielectric Coolant Fluid",
        "Epoxy Encapsulant",
        "Etching Solvent Grade-A",
        "Silicone Gasket Compound",
    ),
    "Packaging & Logistics": (
        "ESD Moisture Barrier Bag",
        "Molded Pulp Cushion Tray",
        "RFID Smart Pallet Tag",
        "Corrugated Export Crate",
        "Tamper-Evident Seal",
        "Desiccant Canister Pack",
    ),
}

EVENT_TYPES: dict[str, tuple[tuple[float, float], tuple[int, int], tuple[float, float], tuple[int, int]]] = {
    # event_type: (severity_range, duration_range, capacity_loss_range, lt_shock_range)
    "port_congestion": ((45.0, 82.0), (5, 18), (15.0, 45.0), (4, 14)),
    "natural_disaster": ((65.0, 96.0), (7, 25), (35.0, 90.0), (7, 21)),
    "geopolitical": ((50.0, 88.0), (10, 30), (20.0, 65.0), (5, 18)),
    "financial_distress": ((40.0, 85.0), (14, 45), (25.0, 75.0), (3, 12)),
    "cyber_outage": ((45.0, 80.0), (3, 12), (20.0, 70.0), (2, 9)),
    "labor_strike": ((35.0, 75.0), (4, 16), (20.0, 60.0), (3, 11)),
}


@dataclass(frozen=True)
class GeneratedDataset:
    """In-memory container holding all deterministic simulated enterprise records."""

    seed: int
    provenance: str
    suppliers: list[dict[str, Any]]
    materials: list[dict[str, Any]]
    supplier_materials: list[dict[str, Any]]
    purchase_orders: list[dict[str, Any]]
    demand_history: list[dict[str, Any]]
    risk_events: list[dict[str, Any]]


def _clip(value: float, low: float, high: float) -> float:
    return float(min(max(value, low), high))


def _month_starts(end_year: int, end_month: int, months: int) -> list[date]:
    """Return chronological list of first-of-month dates for `months` months."""
    result: list[date] = []
    year, month = end_year, end_month
    for _ in range(months):
        result.append(date(year, month, 1))
        month -= 1
        if month == 0:
            month = 12
            year -= 1
    result.reverse()
    return result


def generate_enterprise_dataset(
    seed: int = 42,
    n_suppliers: int = 50,
    n_materials: int = 100,
    n_purchase_orders: int = 2400,
    demand_months: int = 24,
    n_risk_events: int = 120,
    reference_end_date: date = date(2026, 12, 1),
) -> GeneratedDataset:
    """Generate a reproducible, domain-realistic synthetic supply chain dataset."""
    rng = np.random.default_rng(seed)

    suppliers = _generate_suppliers(rng, n_suppliers)
    materials = _generate_materials(rng, n_materials)
    supplier_materials = _generate_supplier_materials(rng, suppliers, materials)
    purchase_orders = _generate_purchase_orders(
        rng=rng,
        suppliers=suppliers,
        materials=materials,
        supplier_materials=supplier_materials,
        n_orders=n_purchase_orders,
        reference_end_date=reference_end_date,
    )
    demand_history = _generate_demand_history(
        rng=rng,
        materials=materials,
        months=demand_months,
        reference_end_date=reference_end_date,
    )
    risk_events = _generate_risk_events(
        rng=rng,
        suppliers=suppliers,
        n_events=n_risk_events,
        reference_end_date=reference_end_date,
    )

    return GeneratedDataset(
        seed=seed,
        provenance=DATASET_PROVENANCE,
        suppliers=suppliers,
        materials=materials,
        supplier_materials=supplier_materials,
        purchase_orders=purchase_orders,
        demand_history=demand_history,
        risk_events=risk_events,
    )


def _generate_suppliers(rng: np.random.Generator, n_suppliers: int) -> list[dict[str, Any]]:
    region_weights = np.array([0.42, 0.28, 0.20, 0.10])
    tier_choices = np.array([1, 2, 3])
    tier_weights = np.array([0.55, 0.30, 0.15])

    suppliers: list[dict[str, Any]] = []
    for idx in range(1, n_suppliers + 1):
        region = str(rng.choice(REGIONS, p=region_weights))
        country = str(rng.choice(REGION_COUNTRIES[region]))
        category = str(rng.choice(CATEGORIES))
        tier = int(rng.choice(tier_choices, p=tier_weights))

        geo_mean, geo_std = REGION_GEO_RISK[region]
        geo_risk = round(_clip(rng.normal(geo_mean, geo_std), 8.0, 92.0), 2)

        # Tier-1 suppliers tend to have higher financial health and larger capacity
        fin_base = 82.0 if tier == 1 else (72.0 if tier == 2 else 64.0)
        financial_health = round(_clip(rng.normal(fin_base, 11.0), 30.0, 98.0), 2)
        esg_base = 76.0 if region in ("EMEA", "NAM") else 66.0
        esg_score = round(_clip(rng.normal(esg_base, 12.0), 32.0, 97.0), 2)

        cap_scale = {1: 450_000, 2: 220_000, 3: 110_000}[tier]
        annual_capacity = int(max(25_000, rng.normal(cap_scale, cap_scale * 0.30)))
        utilization = round(_clip(rng.beta(5.2, 2.1) * 100.0, 35.0, 98.0), 2)

        prefix = SUPPLIER_PREFIXES[(idx - 1) % len(SUPPLIER_PREFIXES)]
        suffix = SUPPLIER_SUFFIXES[((idx - 1) // len(SUPPLIER_PREFIXES)) % len(SUPPLIER_SUFFIXES)]
        name = f"{prefix} {suffix} ({country}) [Simulated]"

        suppliers.append(
            {
                "supplier_code": f"SIM-SUP-{idx:03d}",
                "name": name,
                "country": country,
                "region": region,
                "tier": tier,
                "category": category,
                "financial_health_score": financial_health,
                "geopolitical_risk_index": geo_risk,
                "esg_score": esg_score,
                "annual_capacity_units": annual_capacity,
                "capacity_utilization_pct": utilization,
                "payment_terms_days": int(rng.choice([30, 45, 60, 90], p=[0.35, 0.35, 0.22, 0.08])),
                "is_active": bool(rng.random() > 0.04),
            }
        )
    return suppliers


def _generate_materials(rng: np.random.Generator, n_materials: int) -> list[dict[str, Any]]:
    criticality_levels = np.array(["critical", "high", "medium", "low"])
    criticality_weights = np.array([0.22, 0.33, 0.30, 0.15])
    cost_bands = {
        "Semiconductors": (8.0, 65.0),
        "Precision Mechanics": (12.0, 95.0),
        "Power & Thermal": (15.0, 120.0),
        "PCB & Interconnects": (4.0, 42.0),
        "Specialty Chemicals": (6.0, 55.0),
        "Packaging & Logistics": (1.2, 14.0),
    }
    service_targets = {"critical": 0.985, "high": 0.96, "medium": 0.93, "low": 0.90}

    materials: list[dict[str, Any]] = []
    for idx in range(1, n_materials + 1):
        category = CATEGORIES[(idx - 1) % len(CATEGORIES)]
        templates = MATERIAL_TEMPLATES[category]
        base_name = templates[((idx - 1) // len(CATEGORIES)) % len(templates)]
        variant = f"Rev-{((idx - 1) // (len(CATEGORIES) * len(templates))) + 1}"
        name = f"{base_name} {variant} [Simulated]"

        criticality = str(rng.choice(criticality_levels, p=criticality_weights))
        low_c, high_c = cost_bands[category]
        unit_cost = round(float(rng.uniform(low_c, high_c)), 2)

        # Critical items carry disproportionately higher lost-margin impact per stockout unit
        margin_mult = {"critical": 3.4, "high": 2.4, "medium": 1.7, "low": 1.2}[criticality]
        unit_margin_impact = round(unit_cost * float(rng.uniform(margin_mult * 0.85, margin_mult * 1.25)), 2)

        safety_stock = int(rng.integers(400, 3500))
        reorder_point = safety_stock + int(rng.integers(800, 5000))

        materials.append(
            {
                "sku": f"SIM-SKU-{idx:03d}",
                "name": name,
                "category": category,
                "unit_of_measure": "kg" if category == "Specialty Chemicals" else "unit",
                "criticality_tier": criticality,
                "standard_unit_cost": unit_cost,
                "unit_margin_impact": unit_margin_impact,
                "safety_stock_units": safety_stock,
                "reorder_point_units": reorder_point,
                "target_service_level": service_targets[criticality],
            }
        )
    return materials


def _generate_supplier_materials(
    rng: np.random.Generator,
    suppliers: list[dict[str, Any]],
    materials: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Link materials to 1, 2, or 3 suppliers (~180-190 rows) including single-source risks."""
    active_suppliers = [s for s in suppliers if s["is_active"]]
    by_category: dict[str, list[dict[str, Any]]] = {cat: [] for cat in CATEGORIES}
    for sup in active_suppliers:
        by_category[sup["category"]].append(sup)

    links: list[dict[str, Any]] = []
    n_materials = len(materials)

    # Guarantee both single-source (~30%) and multi-source (~70%) materials
    # With 100 materials: ~30 * 1 + ~52 * 2 + ~18 * 3 = 188 links (within 150-200 target)
    source_counts = rng.choice([1, 2, 3], size=n_materials, p=[0.30, 0.52, 0.18])

    for mat, k in zip(materials, source_counts):
        cat_pool = by_category.get(mat["category"], [])
        if len(cat_pool) < k:
            fallback_pool = [s for s in active_suppliers if s not in cat_pool]
            rng.shuffle(fallback_pool)
            candidate_pool = cat_pool + fallback_pool
        else:
            candidate_pool = list(cat_pool)

        chosen_indices = rng.choice(len(candidate_pool), size=int(k), replace=False)
        chosen_suppliers = [candidate_pool[i] for i in chosen_indices]

        if k == 1:
            shares = [100.0]
        elif k == 2:
            primary_share = round(float(rng.uniform(58.0, 80.0)), 2)
            shares = [primary_share, round(100.0 - primary_share, 2)]
        else:
            raw = rng.dirichlet([4.5, 2.5, 1.5]) * 100.0
            s0 = round(float(raw[0]), 2)
            s1 = round(float(raw[1]), 2)
            s2 = round(100.0 - s0 - s1, 2)
            shares = sorted([s0, s1, s2], reverse=True)

        for rank, (sup, share) in enumerate(zip(chosen_suppliers, shares)):
            cost_factor = float(rng.uniform(0.90, 1.15))
            if sup["region"] in ("EMEA", "NAM"):
                cost_factor *= 1.06
            unit_cost = round(max(0.5, mat["standard_unit_cost"] * cost_factor), 2)

            base_lt = {"APAC": 26, "LATAM": 22, "EMEA": 15, "NAM": 11}[sup["region"]]
            lead_time = int(max(4, rng.normal(base_lt, 4.5)))
            moq = int(rng.choice([50, 100, 250, 500, 1000]))
            monthly_cap = max(moq * 4, int(sup["annual_capacity_units"] / 12 * rng.uniform(0.20, 0.45)))

            links.append(
                {
                    "supplier_code": sup["supplier_code"],
                    "sku": mat["sku"],
                    "unit_cost": unit_cost,
                    "lead_time_days": lead_time,
                    "min_order_qty": moq,
                    "max_monthly_capacity": monthly_cap,
                    "allocation_share_pct": share,
                    "is_primary": rank == 0,
                    "is_qualified": True,
                }
            )
    return links


def _generate_purchase_orders(
    rng: np.random.Generator,
    suppliers: list[dict[str, Any]],
    materials: list[dict[str, Any]],
    supplier_materials: list[dict[str, Any]],
    n_orders: int,
    reference_end_date: date,
) -> list[dict[str, Any]]:
    sup_map = {s["supplier_code"]: s for s in suppliers}
    mat_map = {m["sku"]: m for m in materials}

    # Weight PO selection by allocation share so primary suppliers receive more POs
    weights = np.array([max(5.0, sm["allocation_share_pct"]) for sm in supplier_materials])
    weights = weights / weights.sum()

    start_window = reference_end_date - timedelta(days=720)
    orders: list[dict[str, Any]] = []

    for idx in range(1, n_orders + 1):
        link = supplier_materials[int(rng.choice(len(supplier_materials), p=weights))]
        sup = sup_map[link["supplier_code"]]
        mat = mat_map[link["sku"]]

        days_offset = int(rng.integers(0, 720))
        order_dt = start_window + timedelta(days=days_offset)
        promised_dt = order_dt + timedelta(days=int(link["lead_time_days"]))

        # Choose realistic transport mode by supplier region & criticality
        if sup["region"] == "APAC":
            mode = str(rng.choice(["ocean", "air"], p=[0.78, 0.22]))
        elif sup["region"] == "LATAM":
            mode = str(rng.choice(["ocean", "air", "road"], p=[0.65, 0.15, 0.20]))
        elif sup["region"] == "EMEA":
            mode = str(rng.choice(["road", "rail", "ocean", "air"], p=[0.48, 0.24, 0.16, 0.12]))
        else:
            mode = str(rng.choice(["road", "rail", "air"], p=[0.68, 0.18, 0.14]))

        # Seasonal winter/typhoon weather and port congestion patterns
        month = order_dt.month
        seasonal_weather_boost = 14.0 if month in (1, 2, 8, 9, 12) else 0.0
        weather_idx = round(
            _clip(rng.beta(2.0, 4.5) * 85.0 + seasonal_weather_boost, 2.0, 98.0), 2
        )
        congestion_base = 42.0 if sup["region"] == "APAC" else (34.0 if sup["region"] == "LATAM" else 24.0)
        if month in (9, 10, 11):  # Peak holiday shipping season
            congestion_base += 15.0
        port_congestion = round(_clip(rng.normal(congestion_base, 18.0), 3.0, 99.0), 2)

        qty_ordered = int(
            max(
                link["min_order_qty"],
                min(link["max_monthly_capacity"], rng.integers(link["min_order_qty"], link["min_order_qty"] * 12 + 200)),
            )
        )
        unit_price = round(link["unit_cost"] * float(rng.uniform(0.97, 1.04)), 2)

        mode_freight_rate = {"ocean": 0.05, "rail": 0.04, "road": 0.06, "air": 0.18}[mode]
        freight_cost = round(
            max(120.0, qty_ordered * unit_price * mode_freight_rate * float(rng.uniform(0.85, 1.25))),
            2,
        )

        # Determine status: recent orders can be open/in_transit
        days_since_order = (reference_end_date - order_dt).days
        if days_since_order < 14 and rng.random() < 0.65:
            status = str(rng.choice(["open", "in_transit"], p=[0.45, 0.55]))
        elif rng.random() < 0.015:
            status = "cancelled"
        else:
            status = "delivered"

        if status == "delivered":
            # Mechanistic delay model connecting utilization, congestion, weather & mode
            util_excess = max(0.0, sup["capacity_utilization_pct"] - 72.0) / 28.0
            mode_congestion_weight = {"ocean": 0.09, "rail": 0.045, "road": 0.035, "air": 0.015}[mode]
            mode_weather_weight = {"ocean": 0.065, "road": 0.06, "rail": 0.05, "air": 0.045}[mode]

            expected_delay = (
                -5.9
                + (port_congestion * mode_congestion_weight)
                + (weather_idx * mode_weather_weight)
                + (util_excess * 5.2)
                + (sup["geopolitical_risk_index"] * 0.025)
                + (1.2 if mat["criticality_tier"] == "critical" and mode == "ocean" else 0.0)
            )
            # Only positive threshold triggers actual late days; otherwise on-time (-1..0)
            raw_delay = expected_delay + float(rng.normal(0.0, 2.0))
            if raw_delay <= 0.5:
                delay_days = int(rng.choice([-1, 0], p=[0.25, 0.75]))
            else:
                delay_days = int(min(35, round(raw_delay)))

            actual_dt = promised_dt + timedelta(days=delay_days)
            shortage_prob = 0.08 if delay_days > 3 else 0.02
            if rng.random() < shortage_prob:
                qty_received = int(max(0, round(qty_ordered * float(rng.uniform(0.88, 0.98)))))
            else:
                qty_received = qty_ordered

            defect_rate = 0.004 + (0.018 * util_excess) + (0.006 if sup["tier"] == 3 else 0.0)
            defective_units = int(min(qty_received, rng.binomial(qty_received, _clip(defect_rate, 0.001, 0.08))))
        else:
            actual_dt = None
            delay_days = None
            qty_received = 0
            defective_units = 0

        orders.append(
            {
                "po_number": f"SIM-PO-{idx:05d}",
                "supplier_code": sup["supplier_code"],
                "sku": mat["sku"],
                "order_date": order_dt,
                "promised_delivery_date": promised_dt,
                "actual_delivery_date": actual_dt,
                "quantity_ordered": qty_ordered,
                "quantity_received": qty_received,
                "defective_units": defective_units,
                "unit_price": unit_price,
                "freight_cost": freight_cost,
                "transport_mode": mode,
                "port_congestion_index": port_congestion,
                "weather_severity_index": weather_idx,
                "status": status,
                "delay_days": delay_days,
            }
        )
    return orders


def _generate_demand_history(
    rng: np.random.Generator,
    materials: list[dict[str, Any]],
    months: int,
    reference_end_date: date,
) -> list[dict[str, Any]]:
    """Generate 24 months of regional demand per SKU with trend, seasonality & promo spikes."""
    periods = _month_starts(reference_end_date.year, reference_end_date.month, months)
    region_scale = {"NAM": 1.35, "EMEA": 1.15, "APAC": 1.25, "LATAM": 0.55}

    rows: list[dict[str, Any]] = []
    for mat in materials:
        base_monthly = float(rng.integers(900, 5500))
        annual_growth = float(rng.uniform(-0.04, 0.14))
        season_phase = float(rng.uniform(0.0, 2.0 * np.pi))
        season_amp = float(rng.uniform(0.08, 0.28))
        selling_price = round(mat["standard_unit_cost"] + mat["unit_margin_impact"], 2)

        for region in REGIONS:
            reg_factor = region_scale[region] * float(rng.uniform(0.85, 1.15))
            for t_idx, period_dt in enumerate(periods):
                trend = 1.0 + annual_growth * (t_idx / 12.0)
                seasonal = 1.0 + season_amp * np.sin(2.0 * np.pi * (t_idx % 12) / 12.0 + season_phase)
                is_promo = bool(period_dt.month in (5, 11) and rng.random() < 0.35)
                promo_lift = float(rng.uniform(1.15, 1.32)) if is_promo else 1.0

                mean_demand = base_monthly * reg_factor * trend * seasonal * promo_lift
                actual_demand = int(max(50, round(rng.normal(mean_demand, mean_demand * 0.09))))
                forecast_baseline = int(max(50, round(mean_demand * float(rng.normal(1.0, 0.07)))))

                rows.append(
                    {
                        "sku": mat["sku"],
                        "period_date": period_dt,
                        "region": region,
                        "actual_demand_units": actual_demand,
                        "forecast_baseline_units": forecast_baseline,
                        "unit_selling_price": selling_price,
                        "is_promotional_period": is_promo,
                    }
                )
    return rows


def _generate_risk_events(
    rng: np.random.Generator,
    suppliers: list[dict[str, Any]],
    n_events: int,
    reference_end_date: date,
) -> list[dict[str, Any]]:
    """Generate 100+ simulated historical & scenario disruption events."""
    event_names = list(EVENT_TYPES.keys())
    start_window = reference_end_date - timedelta(days=720)
    events: list[dict[str, Any]] = []

    for idx in range(1, n_events + 1):
        event_type = str(rng.choice(event_names))
        sev_range, dur_range, loss_range, shock_range = EVENT_TYPES[event_type]

        # ~75% tied to a specific supplier, ~25% macro regional events (supplier_code=None)
        if rng.random() < 0.75:
            sup = suppliers[int(rng.integers(0, len(suppliers)))]
            sup_code: str | None = sup["supplier_code"]
            region = sup["region"]
            scope_label = sup["name"]
        else:
            sup_code = None
            region = str(rng.choice(REGIONS))
            scope_label = f"{region} regional corridor"

        severity = round(float(rng.uniform(*sev_range)), 2)
        duration = int(rng.integers(dur_range[0], dur_range[1] + 1))
        cap_loss = round(float(rng.uniform(*loss_range)), 2)
        lt_shock = int(rng.integers(shock_range[0], shock_range[1] + 1))
        start_dt = start_window + timedelta(days=int(rng.integers(0, 720)))

        events.append(
            {
                "event_code": f"SIM-EVT-{idx:04d}",
                "supplier_code": sup_code,
                "region": region,
                "event_type": event_type,
                "severity_score": severity,
                "start_date": start_dt,
                "duration_days": duration,
                "capacity_loss_pct": cap_loss,
                "lead_time_shock_days": lt_shock,
                "description": (
                    f"[SIMULATED] {event_type.replace('_', ' ').title()} impacting "
                    f"{scope_label} ({region}) for {duration} days."
                ),
                "is_simulated": True,
            }
        )
    return events
