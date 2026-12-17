from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from app.dashboard import (
    forecast_demand,
    get_session_factory,
    load_portfolio_snapshot,
    run_allocation,
    run_disruption,
)
from src.db.models import Material, Supplier
from sqlalchemy import select


st.set_page_config(page_title="SupplyChainIQ | Command Center", page_icon="◈", layout="wide", initial_sidebar_state="expanded")

NAVY = "#07111f"
PANEL = "#101d2d"
MUTED = "#9aacbf"
TEAL = "#35d0ba"
BLUE = "#66a9ff"
AMBER = "#f4b860"
RED = "#fa7185"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --bg:#07111f; --panel:#101d2d; --line:#22344a; --text:#edf4fb; --muted:#9aacbf; --teal:#35d0ba; }
.stApp { background: radial-gradient(ellipse at 76% -14%, #183551 0, #07111f 42%); color:var(--text); font-family:'DM Sans',sans-serif; }
[data-testid="stHeader"] { background:rgba(7,17,31,.72); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0b1726,#08111e); border-right:1px solid #22344a; }
[data-testid="stSidebar"] * { font-family:'DM Sans',sans-serif; }
.block-container { max-width:1500px; padding-top:1.6rem; padding-bottom:3rem; }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; letter-spacing:-.035em; color:#edf4fb; }
.kicker { color:#63d9c7; text-transform:uppercase; letter-spacing:.16em; font-size:.68rem; font-weight:700; }
.hero-title { font-family:'Manrope',sans-serif; font-size:2rem; line-height:1.15; font-weight:800; margin:.2rem 0 .4rem; }
.hero-sub { color:#9aacbf; font-size:.95rem; }
.metric-card { border:1px solid #22344a; background:linear-gradient(145deg,rgba(18,34,52,.96),rgba(12,25,40,.96)); border-radius:15px; padding:17px 18px; min-height:120px; box-shadow:0 10px 28px rgba(0,0,0,.12); }
.metric-label { color:#9aacbf; font-size:.77rem; font-weight:600; letter-spacing:.02em; }
.metric-value { color:#f2f7fc; font-family:'Manrope',sans-serif; font-size:1.72rem; font-weight:800; margin-top:8px; }
.metric-foot { color:#8297ad; font-size:.72rem; margin-top:5px; }
.section-head { display:flex; align-items:center; justify-content:space-between; margin:1.2rem 0 .65rem; }
.section-head h3 { font-size:1.05rem; margin:0; }
.pill { display:inline-block; border:1px solid #2c455d; color:#b8cadb; padding:4px 9px; border-radius:999px; font-size:.68rem; background:#102033; }
.notice { background:#111f30; border:1px solid #23384e; border-left:3px solid #35d0ba; border-radius:10px; padding:12px 15px; color:#c4d3e0; font-size:.84rem; }
[data-testid="stDataFrame"] { border:1px solid #22344a; border-radius:12px; }
.stButton > button { border-radius:9px; border:1px solid #2e5369; background:#133448; color:#eaf8f8; font-weight:700; }
.stButton > button:hover { border-color:#35d0ba; color:#35d0ba; }
[data-baseweb="select"] > div, [data-baseweb="input"] > div { background:#101d2d; border-color:#2a4057; }
[data-testid="stMetric"] { background:#101d2d; border:1px solid #22344a; padding:14px; border-radius:12px; }
hr { border-color:#22344a; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)


def money(value):
    if value >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    if value >= 1_000:
        return f"${value / 1_000:,.1f}K"
    return f"${value:,.0f}"


def card(label, value, note=""):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-foot">{note}</div></div>', unsafe_allow_html=True)


def heading(title, subtitle=None):
    st.markdown(f'<div class="section-head"><h3>{title}</h3></div>', unsafe_allow_html=True)
    if subtitle:
        st.caption(subtitle)


def chart_theme(fig, height=340):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color="#c7d5e2", size=12),
        margin=dict(l=12, r=12, t=24, b=12), legend=dict(orientation="h", y=1.12, x=0),
        xaxis=dict(gridcolor="#1d3044", linecolor="#263a50", zerolinecolor="#263a50"),
        yaxis=dict(gridcolor="#1d3044", linecolor="#263a50", zerolinecolor="#263a50"),
    )
    return fig


st.sidebar.markdown('<div style="padding:8px 5px 18px"><div style="font-size:1.45rem;font-weight:800;font-family:Manrope,sans-serif;color:#eef5fb">◈ SupplyChain<span style="color:#35d0ba">IQ</span></div><div style="color:#8297ad;font-size:.72rem;letter-spacing:.12em;text-transform:uppercase;margin-top:4px">Risk intelligence platform</div></div>', unsafe_allow_html=True)
page = st.sidebar.radio("WORKSPACE", ["Command Center", "Supplier Intelligence", "Demand Forecast", "Procurement Optimizer", "Disruption Simulator", "Monitoring & Actions"], label_visibility="visible")
st.sidebar.markdown("---")
st.sidebar.markdown('<span class="pill">● Connected · SQLite</span>', unsafe_allow_html=True)
st.sidebar.caption("Data source: local project database")
st.sidebar.caption("Portfolio records are synthetic demonstration data.")
if st.sidebar.button("Refresh portfolio snapshot", use_container_width=True):
    load_portfolio_snapshot.clear()
    forecast_demand.clear()
    st.rerun()

try:
    data = load_portfolio_snapshot()
except Exception as exc:
    st.error(f"Portfolio data could not be loaded: {exc}")
    st.info("Check the configured SQLite database and its schema. The dashboard does not seed or regenerate data automatically.")
    st.stop()

orders = pd.DataFrame(data["orders"])
suppliers = pd.DataFrame(data["suppliers"])
materials = pd.DataFrame(data["materials"])
profiles = pd.DataFrame([{
    "Supplier": p["kpis"]["supplier_name"], "Code": p["kpis"]["supplier_code"],
    "Region": p["kpis"]["region"], "Score": p["composite_risk_score"],
    "Tier": p["risk_tier"], "Explanation": p["summary_explanation"],
    "Drivers": p["driver_scores"], "Contributions": p["driver_contributions"],
    "OTIF %": p["kpis"]["otif_pct"], "Spend share %": p["kpis"]["spend_share_pct"],
    "Utilization %": p["kpis"]["capacity_utilization_pct"],
    "Single-source materials": p["kpis"]["single_source_material_count"],
    "Critical single-source": p["kpis"]["critical_single_source_count"],
    "Risk events": p["kpis"]["direct_risk_event_count"],
} for p in data["risk_profiles"]])

st.markdown('<div class="kicker">Supply chain decision intelligence</div>', unsafe_allow_html=True)
st.markdown(f'<div class="hero-title">{page}</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">A connected view of supplier exposure, demand signals and procurement decisions.</div>', unsafe_allow_html=True)
st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
st.markdown('<div class="notice">DEMONSTRATION DATA · Synthetic supplier, purchase order, demand and disruption records. Model outputs are proof-of-concept and are not validated for real-world decisions.</div>', unsafe_allow_html=True)
st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)

# Executive overview
if page == "Command Center":
    delivered = [k for k in data["kpis"] if k["delivered_po_count"]]
    delivered_n = sum(k["delivered_po_count"] for k in delivered)
    on_time_n = sum(k["delivered_po_count"] * (k["on_time_rate_pct"] or 0) / 100 for k in delivered)
    on_time = (on_time_n / delivered_n * 100) if delivered_n else None
    non_cancelled = orders[orders.status != "cancelled"] if not orders.empty else orders
    spend = float((non_cancelled.quantity_ordered * non_cancelled.unit_price + non_cancelled.freight_cost).sum()) if not non_cancelled.empty else 0
    high_count = int(profiles.Tier.isin(["High", "Critical"]).sum()) if not profiles.empty else 0
    c = st.columns(5)
    with c[0]: card("ACTIVE SUPPLIERS", f"{data['active_supplier_count']:,}", f"of {data['supplier_count']:,} in portfolio")
    with c[1]: card("PORTFOLIO SPEND", money(spend), "Non-cancelled purchase orders")
    with c[2]: card("ON-TIME DELIVERY", f"{on_time:.1f}%" if on_time is not None else "—", f"Weighted across {delivered_n:,} delivered orders")
    with c[3]: card("ELEVATED RISK", f"{high_count:,}", "High or critical supplier tiers")
    with c[4]: card("CRITICAL SINGLE-SOURCE", f"{len(data['single_source']):,}", "High / critical materials without qualified backup")

    left, right = st.columns([1.35, 1])
    with left:
        heading("Procurement spend trend", "Monthly order value from existing purchase order records")
        if not non_cancelled.empty:
            trend = non_cancelled.copy()
            trend["month"] = pd.to_datetime(trend.order_date).dt.to_period("M").dt.to_timestamp()
            trend["spend"] = trend.quantity_ordered * trend.unit_price + trend.freight_cost
            monthly = trend.groupby("month", as_index=False).spend.sum()
            fig = px.area(monthly, x="month", y="spend", color_discrete_sequence=[TEAL])
            fig.update_traces(line=dict(width=2), fillcolor="rgba(53,208,186,.14)", hovertemplate="%{x|%b %Y}<br>$%{y:,.0f}<extra></extra>")
            fig.update_yaxes(title="Spend", tickprefix="$", tickformat="~s")
            st.plotly_chart(chart_theme(fig), use_container_width=True)
        else:
            st.info("No purchase order records are available.")
    with right:
        heading("Supplier risk distribution", "Existing explainable portfolio scoring")
        dist = pd.DataFrame({"Tier": list(data["risk_distribution"]), "Suppliers": list(data["risk_distribution"].values())})
        if dist.Suppliers.sum():
            order = ["Low", "Medium", "High", "Critical"]
            fig = px.bar(dist, x="Tier", y="Suppliers", color="Tier", category_orders={"Tier": order},
                         color_discrete_map={"Low":"#35d0ba", "Medium":"#66a9ff", "High":"#f4b860", "Critical":"#fa7185"})
            fig.update_layout(showlegend=False)
            st.plotly_chart(chart_theme(fig), use_container_width=True)
        else:
            st.info("Risk distribution is unavailable for this portfolio.")
    heading("Priority alerts", "Items ranked from the current supplier risk report and operational records")
    alerts = []
    for _, row in profiles.iterrows():
        if row.Tier in ("Critical", "High"):
            alerts.append({"Priority": "Critical" if row.Tier == "Critical" else "High", "Signal": f"{row.Code} · {row.Supplier}", "Evidence": row.Explanation, "Action": "Review contingency coverage and current open orders"})
    for item in data["single_source"][:8]:
        alerts.append({"Priority":"High", "Signal":f"Single-source · {item['sku']}", "Evidence":f"{item['material_name']} has no qualified backup; sole source {item['sole_supplier_code']}.", "Action":"Qualify an alternate source or review buffer policy"})
    for item in data["high_utilization"][:8]:
        k = item["kpis"]
        alerts.append({"Priority":"Medium", "Signal":f"Capacity · {k['supplier_code']}", "Evidence":f"Utilization at {k['capacity_utilization_pct']:.1f}%.", "Action":"Validate available surge capacity before new awards"})
    if alerts:
        st.dataframe(pd.DataFrame(alerts).head(12), hide_index=True, use_container_width=True)
    else:
        st.success("No elevated supplier or sourcing alerts were returned by the current analytics.")

# Supplier risk detail
elif page == "Supplier Intelligence":
    left, right = st.columns([1.5, 1])
    with left:
        heading("Supplier risk register", "Scores and explanations are returned by src.analytics.risk_scoring")
        if profiles.empty:
            st.info("No supplier profiles to display.")
        else:
            tier_filter = st.multiselect("Risk tiers", ["Critical", "High", "Medium", "Low"], default=["Critical", "High", "Medium", "Low"])
            filtered = profiles[profiles.Tier.isin(tier_filter)].copy()
            st.dataframe(filtered[["Code", "Supplier", "Region", "Score", "Tier", "OTIF %", "Utilization %", "Single-source materials", "Explanation"]], hide_index=True, use_container_width=True, height=460,
                         column_config={"Score":st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%.1f"), "Explanation":st.column_config.TextColumn(width="large")})
    with right:
        heading("Risk score methodology")
        st.markdown(f'<div class="notice">{data["risk_methodology"]}</div>', unsafe_allow_html=True)
        st.caption("Driver contributions are the weighted components returned by the scoring engine.")
        if not profiles.empty:
            selected_code = st.selectbox("Inspect supplier", profiles.Code.tolist())
            selected = profiles[profiles.Code == selected_code].iloc[0]
            st.markdown(f"**{selected.Supplier}** · {selected.Region} · **{selected.Tier}**")
            drivers = pd.DataFrame({"Driver":list(selected.Drivers), "Driver score":list(selected.Drivers.values()), "Weighted contribution":list(selected.Contributions.values())}).sort_values("Weighted contribution")
            fig = px.bar(drivers, x="Weighted contribution", y="Driver", orientation="h", color="Driver score", color_continuous_scale=["#35d0ba", "#f4b860", "#fa7185"])
            st.plotly_chart(chart_theme(fig, 300), use_container_width=True)
            st.write(selected.Explanation)
            st.caption(f"OTIF {selected['OTIF %'] if pd.notna(selected['OTIF %']) else 'n/a'}% · Spend concentration {selected['Spend share %']:.1f}% · {int(selected['Risk events'])} direct risk events")
    heading("Critical sourcing bottlenecks")
    if data["single_source"]:
        st.dataframe(pd.DataFrame(data["single_source"])[["sku", "material_name", "category", "criticality_tier", "sole_supplier_code", "sole_supplier_name", "lead_time_days"]], hide_index=True, use_container_width=True)
    else:
        st.info("No critical or high single-source materials were identified.")

# Demand forecasting
elif page == "Demand Forecast":
    heading("Recursive quantile demand outlook", "Uses saved P10 / P50 / P90 models and the existing leakage-aware recursive forecast function.")
    st.caption("Future prices and promotion flags are carried forward from the latest record for each SKU-region series. This assumption is displayed because future exogenous plans are not present in the database.")
    horizon = st.slider("Forecast horizon (months)", 1, 6, 6)
    try:
        with st.spinner("Loading saved models and preparing forecast horizon…"):
            forecast, disclaimer = forecast_demand(horizon)
        st.markdown(f'<div class="notice">{disclaimer}</div>', unsafe_allow_html=True)
        if forecast.empty:
            st.info("No forecast rows were produced.")
        else:
            sku_list = sorted(forecast.sku.unique())
            chosen_skus = st.multiselect("Filter SKUs", sku_list, default=sku_list[:min(6, len(sku_list))])
            subset = forecast[forecast.sku.isin(chosen_skus)] if chosen_skus else forecast.iloc[0:0]
            if not subset.empty:
                series = subset.groupby("period_date", as_index=False)[["p10", "p50", "p90"]].sum()
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=series.period_date, y=series.p90, line=dict(width=0), showlegend=False, name="P90"))
                fig.add_trace(go.Scatter(x=series.period_date, y=series.p10, line=dict(width=0), fill="tonexty", fillcolor="rgba(102,169,255,.16)", name="P10–P90 range"))
                fig.add_trace(go.Scatter(x=series.period_date, y=series.p50, line=dict(color=TEAL, width=3), name="P50"))
                fig.update_yaxes(title="Forecast units")
                st.plotly_chart(chart_theme(fig, 390), use_container_width=True)
                monthly = series.copy()
                monthly["period_date"] = pd.to_datetime(monthly.period_date).dt.strftime("%b %Y")
                st.dataframe(monthly.rename(columns={"period_date":"Period", "p10":"P10 units", "p50":"P50 units", "p90":"P90 units"}), hide_index=True, use_container_width=True)
                heading("Highest P50 demand SKUs")
                ranking = subset.groupby(["sku", "region"], as_index=False).p50.sum().sort_values("p50", ascending=False).head(12)
                st.dataframe(ranking.rename(columns={"sku":"SKU", "region":"Region", "p50":"Horizon P50 units"}), hide_index=True, use_container_width=True)
            else:
                st.info("Choose at least one SKU to display the forecast.")
    except Exception as exc:
        st.error(f"Demand forecast is unavailable: {exc}")
        st.info("The saved demand artifacts must match the installed scikit-learn / XGBoost environment and current database feature schema.")

# Procurement optimizer
elif page == "Procurement Optimizer":
    heading("Risk-adjusted supplier allocation", "Calls the existing SciPy MILP optimizer with active qualified supplier links, supplier risk scores, MOQ and capacity constraints.")
    if materials.empty:
        st.info("No materials are available for procurement planning.")
    else:
        chosen = st.selectbox("Material", materials.to_dict("records"), format_func=lambda m: f"{m['sku']} · {m['name']} · {m['criticality'].title()} criticality")
        with st.form("allocation_form"):
            quantity = st.number_input("Required units", min_value=1, value=max(1, int(chosen["reorder_point"] or chosen["safety_stock"] or 1)), step=1)
            risk_weight = st.slider("Risk adjustment weight", 0.0, 0.5, 0.1, 0.01, help="Optimizer proxy applied to unit cost × supplier risk score. This is not a calibrated disruption-loss estimate.")
            submitted = st.form_submit_button("Optimize allocation", use_container_width=True)
        if submitted:
            try:
                with st.spinner("Solving supplier allocation…"):
                    result = run_allocation({int(chosen["id"]): int(quantity)}, float(risk_weight))
                m = st.columns(4)
                with m[0]: card("SOLVER STATUS", result.status.upper(), result.solver_message)
                with m[1]: card("PROCUREMENT COST", money(result.total_procurement_cost), "Quantity × qualified-link unit cost")
                with m[2]: card("RISK COST PROXY", money(result.total_risk_penalty), "Transparent objective component; not expected loss")
                with m[3]: card("DEMAND COVERED", f"{result.total_allocated:,} / {result.total_demand:,}", "Exact demand satisfaction")
                rows = pd.DataFrame([r.__dict__ for r in result.allocations])
                if not rows.empty:
                    st.plotly_chart(chart_theme(px.bar(rows, x="supplier_code", y="quantity", color="risk_score", color_continuous_scale=[TEAL, AMBER, RED], labels={"supplier_code":"Supplier", "quantity":"Allocated units", "risk_score":"Risk score"})), use_container_width=True)
                    st.dataframe(rows.rename(columns={"supplier_code":"Supplier", "quantity":"Units", "unit_cost":"Unit cost", "procurement_cost":"Extended cost", "lead_time_days":"Lead time (days)", "risk_score":"Risk score"}), hide_index=True, use_container_width=True)
            except Exception as exc:
                st.error(f"Allocation could not be optimized: {exc}")
                st.info("Review supplier qualification, monthly capacity, MOQ and the selected demand before retrying.")

# What-if simulator
elif page == "Disruption Simulator":
    heading("Supply disruption scenario", "Deterministic capacity and lead-time exposure using the transparent scenario calculator in src.simulation.disruption.")
    with st.form("scenario_form"):
        scope = st.radio("Scenario scope", ["One supplier", "Region", "Entire portfolio"], horizontal=True)
        supplier_choices = data["suppliers"]
        if scope == "One supplier":
            supplier_label = st.selectbox("Supplier", supplier_choices, format_func=lambda s: f"{s['code']} · {s['name']} · {s['region']}")
            supplier_id, region = int(supplier_label["id"]), None
        elif scope == "Region":
            region = st.selectbox("Region", data["regions"])
            supplier_id = None
        else:
            supplier_id, region = None, None
        scenario_type = st.selectbox("Event archetype", ["Port congestion", "Severe weather", "Geopolitical disruption", "Supplier outage", "Custom scenario"])
        defaults = {"Port congestion":(25, 7), "Severe weather":(50, 14), "Geopolitical disruption":(35, 10), "Supplier outage":(70, 21), "Custom scenario":(20, 5)}
        loss_default, shock_default = defaults[scenario_type]
        loss = st.slider("Assumed capacity loss (%)", 0, 100, loss_default, 5)
        shock = st.slider("Assumed lead-time increase (days)", 0, 60, shock_default)
        simulate = st.form_submit_button("Run scenario", use_container_width=True)
    if simulate:
        try:
            result = run_disruption(capacity_loss_pct=loss, lead_time_shock_days=shock, supplier_id=supplier_id, region=region)
            m = st.columns(4)
            with m[0]: card("AFFECTED SUPPLIERS", f"{result.affected_supplier_count:,}", "Active suppliers in selected scope")
            with m[1]: card("MONTHLY CAPACITY AT RISK", f"{result.monthly_capacity_at_risk:,.0f} units", "Estimated unused capacity × assumed loss")
            with m[2]: card("MATERIALS EXPOSED", f"{result.impacted_material_count:,}", "Qualified sourcing links; backups not netted")
            with m[3]: card("CRITICAL / HIGH MATERIALS", f"{result.critical_material_count:,}", "Unique exposed materials")
            if result.impacts:
                frame = pd.DataFrame([i.to_dict() for i in result.impacts]).sort_values("monthly_capacity_at_risk", ascending=False)
                st.plotly_chart(chart_theme(px.bar(frame.head(15), x="supplier_code", y="monthly_capacity_at_risk", color="monthly_capacity_at_risk", color_continuous_scale=[TEAL, RED], labels={"supplier_code":"Supplier", "monthly_capacity_at_risk":"Capacity at risk (units/month)"})), use_container_width=True)
                st.dataframe(frame, hide_index=True, use_container_width=True)
            else:
                st.info("No active suppliers matched this scenario scope.")
            st.markdown("**Scenario assumptions**")
            for assumption in result.assumptions:
                st.markdown(f"- {assumption}")
        except Exception as exc:
            st.error(f"Scenario could not be calculated: {exc}")

# Monitoring and actions
elif page == "Monitoring & Actions":
    heading("Operational monitoring", "Signals are derived from current database records and existing KPI / risk analytics.")
    alerts = []
    for p in data["risk_profiles"]:
        k = p["kpis"]
        if p["risk_tier"] in ("Critical", "High"):
            alerts.append({"Priority":p["risk_tier"], "Type":"Supplier risk", "Entity":f"{k['supplier_code']} · {k['supplier_name']}", "Signal":p["summary_explanation"], "Recommended action":"Review open purchase orders, alternate sources and supplier recovery plan."})
        if k["capacity_utilization_pct"] >= 85:
            alerts.append({"Priority":"Medium", "Type":"Capacity", "Entity":k["supplier_code"], "Signal":f"Capacity utilization is {k['capacity_utilization_pct']:.1f}%.", "Recommended action":"Confirm available surge capacity and consider a split award."})
        if k["critical_single_source_count"]:
            alerts.append({"Priority":"High", "Type":"Dependency", "Entity":k["supplier_code"], "Signal":f"{k['critical_single_source_count']} critical material(s) have no qualified backup.", "Recommended action":"Start alternate supplier qualification or review safety stock coverage."})
    if alerts:
        table = pd.DataFrame(alerts).drop_duplicates(subset=["Priority", "Type", "Entity", "Signal"])
        order = {"Critical":0, "High":1, "Medium":2, "Low":3}
        table["_rank"] = table.Priority.map(order)
        table = table.sort_values(["_rank", "Type", "Entity"]).drop(columns="_rank")
        st.dataframe(table, hide_index=True, use_container_width=True, height=480)
        st.download_button("Download current action register", table.to_csv(index=False).encode("utf-8"), "supplychainiq_actions.csv", "text/csv")
    else:
        st.success("No elevated monitoring alerts were returned by current analytics.")
    heading("Recorded disruption events", "Event records retain their simulated / observed flag from the database.")
    events = pd.DataFrame(data["events"])
    if not events.empty:
        events["Source"] = events.simulated.map({True:"Simulated", False:"Recorded as observed"})
        st.dataframe(events.rename(columns={"code":"Event", "region":"Region", "type":"Type", "severity":"Severity", "start_date":"Start date", "duration":"Duration (days)", "description":"Description"})[["Event", "Region", "Type", "Severity", "Start date", "Duration (days)", "Source", "Description"]], hide_index=True, use_container_width=True)
    else:
        st.info("No risk event records are available.")
