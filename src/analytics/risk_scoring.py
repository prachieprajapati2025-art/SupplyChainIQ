"""Explainable, rule-based analytical supplier risk scoring and portfolio analysis.

IMPORTANT: This module implements a transparent, deterministic rule-based
weighted scoring model (NOT a machine learning prediction). ML-based delivery
delay prediction and demand forecasting belong to ``src/models/``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.analytics.kpis import SupplierKPIs, compute_supplier_kpis
from src.db.models import Material, Supplier, SupplierMaterial


RiskTier = Literal["Low", "Medium", "High", "Critical"]
ScoringMode = Literal["v1_linear", "v2_calibrated"]

METHODOLOGY_NOTE = (
    "Rule-based analytical weighted risk model (0-100 scale; higher = greater risk). "
    "Not an ML prediction."
)

V2_METHODOLOGY_NOTE = (
    "Proposed calibrated business risk model (80% weighted score + 20% max driver, "
    "thresholds 25/48/70, governance escalations) evaluated on a simulated supplier dataset. "
    "Not an ML prediction and not validated against real-world supplier failures."
)

# Business-weighted risk dimensions (weights sum strictly to 1.00).
# Rationale:
# - delivery_reliability (0.25): Direct impact of late/incomplete deliveries on production continuity.
# - financial_and_quality (0.20): Vendor insolvency/distress exposure and incoming defect risk.
# - geopolitical_and_disruption (0.20): Regional instability plus observed disruption frequency/severity.
# - capacity_pressure (0.15): High utilization (>80-85%) removes surge buffer and triggers delays.
# - single_source_dependency (0.12): Structural bottleneck exposure when no backup vendor is qualified.
# - esg_and_concentration (0.08): ESG compliance risk and portfolio spend over-concentration.
RISK_WEIGHTS: dict[str, float] = {
    "delivery_reliability": 0.25,
    "financial_and_quality": 0.20,
    "geopolitical_and_disruption": 0.20,
    "capacity_pressure": 0.15,
    "single_source_dependency": 0.12,
    "esg_and_concentration": 0.08,
}

# V2 proposed calibration weights reducing delivery/capacity overlap (r = 0.647 in audit)
# and increasing weight on single-source structural bottlenecks.
V2_RISK_WEIGHTS: dict[str, float] = {
    "delivery_reliability": 0.28,
    "financial_and_quality": 0.20,
    "geopolitical_and_disruption": 0.18,
    "capacity_pressure": 0.12,
    "single_source_dependency": 0.15,
    "esg_and_concentration": 0.07,
}

V2_PEAK_BLEND: float = 0.20

RISK_TIER_THRESHOLDS: tuple[tuple[float, RiskTier], ...] = (
    (25.0, "Low"),
    (50.0, "Medium"),
    (75.0, "High"),
)

V2_TIER_THRESHOLDS: tuple[tuple[float, RiskTier], ...] = (
    (25.0, "Low"),
    (48.0, "Medium"),
    (70.0, "High"),
)


@dataclass(frozen=True)
class SupplierRiskProfile:
    """Complete supplier KPI + explainable risk score profile."""

    risk_rank: int
    kpis: SupplierKPIs
    composite_risk_score: float
    risk_tier: RiskTier
    driver_scores: dict[str, float]
    driver_contributions: dict[str, float]
    explanation_reasons: list[str]
    summary_explanation: str
    methodology_note: str = METHODOLOGY_NOTE
    scoring_mode: ScoringMode = "v1_linear"
    escalated_from_tier: RiskTier | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CriticalSingleSourceMaterial:
    """Material lacking a qualified backup supplier, ranked by financial criticality."""

    material_id: int
    sku: str
    material_name: str
    category: str
    criticality_tier: str
    unit_margin_impact: float
    sole_supplier_id: int
    sole_supplier_code: str
    sole_supplier_name: str
    sole_supplier_region: str
    lead_time_days: int
    unit_cost: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SupplierRiskReport:
    """Portfolio-wide supplier risk ranking, bottlenecks, and utilization alerts."""

    methodology_note: str
    weights: dict[str, float]
    total_suppliers: int
    tier_distribution: dict[str, int]
    ranked_profiles: list[SupplierRiskProfile]
    highest_risk_suppliers: list[SupplierRiskProfile]
    critical_single_source_materials: list[CriticalSingleSourceMaterial]
    high_utilization_suppliers: list[SupplierRiskProfile]
    scoring_mode: ScoringMode = "v1_linear"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RiskModelComparisonRow:
    """Side-by-side comparison of V1 (linear) vs V2 (calibrated) scoring for one supplier."""

    supplier_code: str
    supplier_name: str
    region: str
    v1_rank: int
    v1_score: float
    v1_tier: RiskTier
    v2_rank: int
    v2_score: float
    v2_tier: RiskTier
    score_delta: float
    tier_changed: bool
    v2_escalated_from_tier: RiskTier | None
    v2_summary_explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RiskModelComparisonReport:
    """Portfolio-wide side-by-side comparison between V1 and V2 risk scoring models."""

    v1_methodology_note: str
    v2_methodology_note: str
    total_suppliers: int
    v1_tier_distribution: dict[str, int]
    v2_tier_distribution: dict[str, int]
    tier_change_count: int
    escalated_supplier_codes: list[str]
    rows: list[RiskModelComparisonRow]
    top_v2_suppliers: list[SupplierRiskProfile]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return float(min(max(value, low), high))


def assign_risk_tier(
    score: float,
    thresholds: tuple[tuple[float, RiskTier], ...] = RISK_TIER_THRESHOLDS,
) -> RiskTier:
    """Map a 0-100 risk score to Low, Medium, High, or Critical."""
    bounded = _clamp(score)
    for upper_bound, tier in thresholds:
        if bounded < upper_bound:
            return tier
    return "Critical"


def _score_delivery_reliability(kpis: SupplierKPIs) -> tuple[float, str | None]:
    if kpis.delivered_po_count == 0 or kpis.otif_pct is None:
        return (
            35.0,
            "No delivered PO history; assigned neutral delivery reliability baseline (35.0/100).",
        )

    otif_gap = 100.0 - kpis.otif_pct
    avg_delay = kpis.avg_delay_days or 0.0
    lt_std = kpis.lead_time_std_days or 0.0

    delay_penalty = min(100.0, (avg_delay / 7.0) * 100.0)
    variability_penalty = min(100.0, (lt_std / 10.0) * 100.0)
    sub_score = _clamp(0.50 * otif_gap + 0.30 * delay_penalty + 0.20 * variability_penalty)

    if sub_score >= 45.0:
        reason = (
            f"Weak delivery reliability: OTIF {kpis.otif_pct:.1f}%, "
            f"avg delay {avg_delay:.2f}d, lead-time std {lt_std:.2f}d."
        )
    else:
        reason = None
    return round(sub_score, 2), reason


def _score_financial_and_quality(kpis: SupplierKPIs) -> tuple[float, str | None]:
    fin_risk = 100.0 - kpis.financial_health_score
    if kpis.defect_rate_pct is None:
        quality_risk = 30.0
    else:
        quality_risk = min(100.0, (kpis.defect_rate_pct / 4.0) * 100.0)

    sub_score = _clamp(0.70 * fin_risk + 0.30 * quality_risk)
    reasons: list[str] = []
    if kpis.financial_health_score < 65.0:
        reasons.append(
            f"Elevated financial distress risk (financial health {kpis.financial_health_score:.1f}/100)."
        )
    if kpis.defect_rate_pct is not None and kpis.defect_rate_pct >= 1.5:
        reasons.append(f"Elevated incoming defect rate ({kpis.defect_rate_pct:.2f}%).")
    return round(sub_score, 2), " ".join(reasons) if reasons else None


def _score_geopolitical_and_disruption(kpis: SupplierKPIs) -> tuple[float, str | None]:
    geo_risk = kpis.geopolitical_risk_index
    if kpis.direct_risk_event_count > 0:
        event_intensity = min(
            100.0,
            (kpis.direct_risk_event_count * 12.0) + (0.55 * kpis.avg_risk_event_severity),
        )
    else:
        event_intensity = 0.0

    sub_score = _clamp(0.60 * geo_risk + 0.40 * event_intensity)
    reasons: list[str] = []
    if kpis.geopolitical_risk_index >= 50.0:
        reasons.append(
            f"High geopolitical exposure in {kpis.country}/{kpis.region} "
            f"(index {kpis.geopolitical_risk_index:.1f}/100)."
        )
    if kpis.direct_risk_event_count >= 2:
        reasons.append(
            f"{kpis.direct_risk_event_count} historical disruption events "
            f"(avg severity {kpis.avg_risk_event_severity:.1f}/100)."
        )
    return round(sub_score, 2), " ".join(reasons) if reasons else None


def _score_capacity_pressure(kpis: SupplierKPIs) -> tuple[float, str | None]:
    util = _clamp(kpis.capacity_utilization_pct)
    if util <= 65.0:
        sub_score = util * 0.35
    elif util <= 85.0:
        sub_score = 22.75 + ((util - 65.0) / 20.0) * 37.25
    else:
        sub_score = 60.0 + ((util - 85.0) / 15.0) * 40.0

    sub_score = _clamp(sub_score)
    reason = (
        f"Tight capacity utilization ({util:.1f}%) limits surge buffer."
        if util >= 82.0
        else None
    )
    return round(sub_score, 2), reason


def _score_single_source_dependency(kpis: SupplierKPIs) -> tuple[float, str | None]:
    if kpis.single_source_material_count == 0:
        return 0.0, None

    sub_score = _clamp(
        (kpis.single_source_exposure_pct * 0.45)
        + (kpis.single_source_material_count * 10.0)
        + (kpis.critical_single_source_count * 18.0)
    )
    crit_note = (
        f", including {kpis.critical_single_source_count} critical SKU(s)"
        if kpis.critical_single_source_count > 0
        else ""
    )
    reason = (
        f"Sole qualified supplier for {kpis.single_source_material_count} SKU(s) "
        f"({kpis.single_source_exposure_pct:.1f}% of supplied catalog{crit_note})."
    )
    return round(sub_score, 2), reason


def _score_esg_and_concentration(kpis: SupplierKPIs) -> tuple[float, str | None]:
    esg_risk = 100.0 - kpis.esg_score
    concentration_risk = min(100.0, kpis.spend_share_pct * 12.0)
    sub_score = _clamp(0.65 * esg_risk + 0.35 * concentration_risk)

    reasons: list[str] = []
    if kpis.esg_score < 60.0:
        reasons.append(f"Low ESG compliance score ({kpis.esg_score:.1f}/100).")
    if kpis.spend_share_pct >= 3.5:
        reasons.append(f"High spend concentration ({kpis.spend_share_pct:.2f}% of portfolio).")
    return round(sub_score, 2), " ".join(reasons) if reasons else None


def _apply_v2_escalations(
    kpis: SupplierKPIs,
    driver_scores: dict[str, float],
    base_tier: RiskTier,
) -> tuple[RiskTier, RiskTier | None, list[str]]:
    """Apply V2 governance guardrails without double-counting correlated delay+capacity."""
    tier: RiskTier = base_tier
    escalation_notes: list[str] = []

    # Treat delivery_reliability and capacity_pressure as one operational execution pillar
    # because audit correlation is r = 0.647 (capacity pressure drives queueing delays).
    independent_pillars_ge_70 = 0
    if max(driver_scores["delivery_reliability"], driver_scores["capacity_pressure"]) >= 70.0:
        independent_pillars_ge_70 += 1
    for dim in (
        "financial_and_quality",
        "geopolitical_and_disruption",
        "single_source_dependency",
    ):
        if driver_scores[dim] >= 70.0:
            independent_pillars_ge_70 += 1

    if independent_pillars_ge_70 >= 2 and tier != "Critical":
        prev_tier = tier
        tier = "Critical"
        escalation_notes.append(
            f"Governance escalation ({prev_tier} -> Critical): "
            f"{independent_pillars_ge_70} independent risk pillars >= 70.0 "
            f"(delivery reliability and capacity pressure counted as one operational execution pillar)."
        )
        return tier, base_tier, escalation_notes

    triggers: list[str] = []
    if driver_scores["delivery_reliability"] >= 75.0:
        triggers.append(
            f"severe delivery reliability failure ({driver_scores['delivery_reliability']:.1f}/100 >= 75.0)"
        )
    if kpis.critical_single_source_count >= 1 and (
        driver_scores["single_source_dependency"] >= 80.0
        or driver_scores["capacity_pressure"] >= 60.0
        or driver_scores["delivery_reliability"] >= 50.0
    ):
        triggers.append(
            f"unmitigated critical single-source bottleneck "
            f"({kpis.critical_single_source_count} critical SKU(s))"
        )

    if triggers and tier in ("Low", "Medium"):
        prev_tier = tier
        tier = "High"
        escalation_notes.append(
            f"Governance escalation ({prev_tier} -> High): " + "; ".join(triggers) + "."
        )
        return tier, base_tier, escalation_notes

    return tier, None, escalation_notes


def score_supplier(
    kpis: SupplierKPIs,
    risk_rank: int = 0,
    scoring_mode: ScoringMode = "v1_linear",
) -> SupplierRiskProfile:
    """Compute an explainable 0-100 risk profile from a supplier's KPIs."""
    if scoring_mode not in ("v1_linear", "v2_calibrated"):
        raise ValueError(
            f"Unsupported scoring_mode {scoring_mode!r}. Expected 'v1_linear' or 'v2_calibrated'."
        )

    scorers = {
        "delivery_reliability": _score_delivery_reliability,
        "financial_and_quality": _score_financial_and_quality,
        "geopolitical_and_disruption": _score_geopolitical_and_disruption,
        "capacity_pressure": _score_capacity_pressure,
        "single_source_dependency": _score_single_source_dependency,
        "esg_and_concentration": _score_esg_and_concentration,
    }

    driver_scores: dict[str, float] = {}
    reasons: list[str] = []
    for dim, fn in scorers.items():
        sub_score, reason = fn(kpis)
        driver_scores[dim] = sub_score
        if reason:
            reasons.append(reason)

    if scoring_mode == "v1_linear":
        driver_contributions = {
            dim: round(driver_scores[dim] * RISK_WEIGHTS[dim], 2)
            for dim in RISK_WEIGHTS
        }
        composite = round(_clamp(sum(driver_contributions.values())), 2)
        tier = assign_risk_tier(composite, thresholds=RISK_TIER_THRESHOLDS)
        escalated_from_tier: RiskTier | None = None
        note = METHODOLOGY_NOTE
    else:
        weighted_sum = sum(
            driver_scores[dim] * V2_RISK_WEIGHTS[dim] for dim in V2_RISK_WEIGHTS
        )
        peak_score = max(driver_scores.values())
        composite = round(
            _clamp((1.0 - V2_PEAK_BLEND) * weighted_sum + V2_PEAK_BLEND * peak_score),
            2,
        )
        driver_contributions = {
            dim: round(
                driver_scores[dim] * V2_RISK_WEIGHTS[dim] * (1.0 - V2_PEAK_BLEND),
                2,
            )
            for dim in V2_RISK_WEIGHTS
        }
        driver_contributions["peak_risk_concentration"] = round(
            peak_score * V2_PEAK_BLEND, 2
        )
        base_tier = assign_risk_tier(composite, thresholds=V2_TIER_THRESHOLDS)
        tier, escalated_from_tier, escalation_notes = _apply_v2_escalations(
            kpis, driver_scores, base_tier
        )
        reasons.extend(escalation_notes)
        note = V2_METHODOLOGY_NOTE

    if not reasons:
        top_dim = max(driver_contributions, key=driver_contributions.get)
        reasons.append(
            f"Balanced vendor profile; largest risk contributor is "
            f"{top_dim.replace('_', ' ')} ({driver_contributions[top_dim]:.2f} pts)."
        )

    summary = f"{tier} risk ({composite:.2f}/100): " + " ".join(reasons[:2])
    if escalated_from_tier is not None and not any(
        "Governance escalation" in r for r in reasons[:2]
    ):
        esc_msg = next(r for r in reasons if "Governance escalation" in r)
        summary = f"{tier} risk ({composite:.2f}/100): {esc_msg}"

    return SupplierRiskProfile(
        risk_rank=risk_rank,
        kpis=kpis,
        composite_risk_score=composite,
        risk_tier=tier,
        driver_scores=driver_scores,
        driver_contributions=driver_contributions,
        explanation_reasons=reasons,
        summary_explanation=summary,
        methodology_note=note,
        scoring_mode=scoring_mode,
        escalated_from_tier=escalated_from_tier,
    )


def rank_suppliers_by_risk(
    kpis_list: list[SupplierKPIs],
    scoring_mode: ScoringMode = "v1_linear",
) -> list[SupplierRiskProfile]:
    """Score and rank suppliers from highest composite risk (rank 1) to lowest."""
    unranked = [score_supplier(kpis, scoring_mode=scoring_mode) for kpis in kpis_list]
    sorted_profiles = sorted(
        unranked,
        key=lambda p: (
            -p.composite_risk_score,
            -p.kpis.critical_single_source_count,
            p.kpis.supplier_code,
        ),
    )
    return [
        SupplierRiskProfile(
            risk_rank=idx,
            kpis=p.kpis,
            composite_risk_score=p.composite_risk_score,
            risk_tier=p.risk_tier,
            driver_scores=p.driver_scores,
            driver_contributions=p.driver_contributions,
            explanation_reasons=p.explanation_reasons,
            summary_explanation=p.summary_explanation,
            methodology_note=p.methodology_note,
            scoring_mode=p.scoring_mode,
            escalated_from_tier=p.escalated_from_tier,
        )
        for idx, p in enumerate(sorted_profiles, start=1)
    ]


def score_all_suppliers(
    session: Session,
    scoring_mode: ScoringMode = "v1_linear",
) -> list[SupplierRiskProfile]:
    """Load database KPIs and return ranked explainable supplier risk profiles."""
    kpis_list = compute_supplier_kpis(session)
    return rank_suppliers_by_risk(kpis_list, scoring_mode=scoring_mode)


def identify_critical_single_source_materials(
    session: Session,
    criticality_tiers: tuple[str, ...] = ("critical", "high"),
) -> list[CriticalSingleSourceMaterial]:
    """Identify materials with only one qualified supplier, prioritizing critical SKUs."""
    materials = {m.id: m for m in session.execute(select(Material)).scalars()}
    suppliers = {s.id: s for s in session.execute(select(Supplier)).scalars()}
    links = list(
        session.execute(
            select(SupplierMaterial).where(SupplierMaterial.is_qualified.is_(True))
        ).scalars()
    )

    links_by_material: dict[int, list[SupplierMaterial]] = defaultdict(list)
    for lnk in links:
        links_by_material[lnk.material_id].append(lnk)

    tier_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    bottlenecks: list[CriticalSingleSourceMaterial] = []

    for mat_id, mat_links in links_by_material.items():
        if len(mat_links) != 1:
            continue
        mat = materials.get(mat_id)
        if mat is None or mat.criticality_tier not in criticality_tiers:
            continue
        sole_link = mat_links[0]
        sup = suppliers.get(sole_link.supplier_id)
        if sup is None:
            continue
        bottlenecks.append(
            CriticalSingleSourceMaterial(
                material_id=mat.id,
                sku=mat.sku,
                material_name=mat.name,
                category=mat.category,
                criticality_tier=mat.criticality_tier,
                unit_margin_impact=mat.unit_margin_impact,
                sole_supplier_id=sup.id,
                sole_supplier_code=sup.supplier_code,
                sole_supplier_name=sup.name,
                sole_supplier_region=sup.region,
                lead_time_days=sole_link.lead_time_days,
                unit_cost=sole_link.unit_cost,
            )
        )

    bottlenecks.sort(
        key=lambda item: (
            tier_order.get(item.criticality_tier, 99),
            -item.unit_margin_impact,
            item.sku,
        )
    )
    return bottlenecks


def identify_high_utilization_suppliers(
    profiles: list[SupplierRiskProfile],
    threshold_pct: float = 85.0,
) -> list[SupplierRiskProfile]:
    """Return suppliers operating at or above the capacity utilization threshold."""
    flagged = [
        p for p in profiles if p.kpis.capacity_utilization_pct >= threshold_pct
    ]
    return sorted(
        flagged,
        key=lambda p: (-p.kpis.capacity_utilization_pct, -p.composite_risk_score),
    )


def analyze_supplier_risk_portfolio(
    session: Session,
    top_n: int = 10,
    utilization_threshold_pct: float = 85.0,
    scoring_mode: ScoringMode = "v1_linear",
) -> SupplierRiskReport:
    """Produce a complete portfolio risk report from current database records."""
    ranked = score_all_suppliers(session, scoring_mode=scoring_mode)
    tier_counts = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}
    for profile in ranked:
        tier_counts[profile.risk_tier] += 1

    critical_single_source = identify_critical_single_source_materials(session)
    high_util = identify_high_utilization_suppliers(
        ranked, threshold_pct=utilization_threshold_pct
    )

    weights = dict(RISK_WEIGHTS) if scoring_mode == "v1_linear" else dict(V2_RISK_WEIGHTS)
    note = METHODOLOGY_NOTE if scoring_mode == "v1_linear" else V2_METHODOLOGY_NOTE

    return SupplierRiskReport(
        methodology_note=note,
        weights=weights,
        total_suppliers=len(ranked),
        tier_distribution=tier_counts,
        ranked_profiles=ranked,
        highest_risk_suppliers=ranked[:top_n],
        critical_single_source_materials=critical_single_source,
        high_utilization_suppliers=high_util,
        scoring_mode=scoring_mode,
    )


def compare_kpis_risk_models(
    kpis_list: list[SupplierKPIs],
    top_n: int = 10,
) -> RiskModelComparisonReport:
    """Compare V1 (linear) and V2 (calibrated) risk scores side by side for KPI records."""
    v1_ranked = rank_suppliers_by_risk(kpis_list, scoring_mode="v1_linear")
    v2_ranked = rank_suppliers_by_risk(kpis_list, scoring_mode="v2_calibrated")

    v1_by_code = {p.kpis.supplier_code: p for p in v1_ranked}
    v1_tiers = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}
    v2_tiers = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}

    rows: list[RiskModelComparisonRow] = []
    escalated_codes: list[str] = []

    for v2_prof in v2_ranked:
        code = v2_prof.kpis.supplier_code
        v1_prof = v1_by_code[code]
        v1_tiers[v1_prof.risk_tier] += 1
        v2_tiers[v2_prof.risk_tier] += 1
        if v2_prof.escalated_from_tier is not None:
            escalated_codes.append(code)

        rows.append(
            RiskModelComparisonRow(
                supplier_code=code,
                supplier_name=v2_prof.kpis.supplier_name,
                region=v2_prof.kpis.region,
                v1_rank=v1_prof.risk_rank,
                v1_score=v1_prof.composite_risk_score,
                v1_tier=v1_prof.risk_tier,
                v2_rank=v2_prof.risk_rank,
                v2_score=v2_prof.composite_risk_score,
                v2_tier=v2_prof.risk_tier,
                score_delta=round(v2_prof.composite_risk_score - v1_prof.composite_risk_score, 2),
                tier_changed=v1_prof.risk_tier != v2_prof.risk_tier,
                v2_escalated_from_tier=v2_prof.escalated_from_tier,
                v2_summary_explanation=v2_prof.summary_explanation,
            )
        )

    return RiskModelComparisonReport(
        v1_methodology_note=METHODOLOGY_NOTE,
        v2_methodology_note=V2_METHODOLOGY_NOTE,
        total_suppliers=len(rows),
        v1_tier_distribution=v1_tiers,
        v2_tier_distribution=v2_tiers,
        tier_change_count=sum(1 for r in rows if r.tier_changed),
        escalated_supplier_codes=escalated_codes,
        rows=rows,
        top_v2_suppliers=v2_ranked[:top_n],
    )


def compare_supplier_risk_models(
    session: Session,
    top_n: int = 10,
) -> RiskModelComparisonReport:
    """Load KPIs from database and compare V1 vs V2 risk scores side by side."""
    kpis_list = compute_supplier_kpis(session)
    return compare_kpis_risk_models(kpis_list, top_n=top_n)
