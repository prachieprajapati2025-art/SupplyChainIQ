"""Automated tests for synthetic dataset generation, distributions, and idempotent seeding."""

from collections import defaultdict
from pathlib import Path

import pandas as pd
import pytest

from src.data import (
    DATASET_PROVENANCE,
    generate_enterprise_dataset,
    get_dataset_statistics,
    seed_database,
)
from src.db import create_db_engine, create_session_factory, init_db, session_scope


@pytest.fixture(scope="module")
def sample_dataset():
    """Generate a default dataset once for structural and statistical tests."""
    return generate_enterprise_dataset(seed=42)


def test_generated_row_counts_meet_targets(sample_dataset) -> None:
    """Dataset meets all portfolio scale targets."""
    assert len(sample_dataset.suppliers) == 50
    assert len(sample_dataset.materials) == 100
    assert 150 <= len(sample_dataset.supplier_materials) <= 200
    assert len(sample_dataset.purchase_orders) >= 2000
    # 100 materials * 24 months * 4 regions = 9,600 demand rows
    assert len(sample_dataset.demand_history) == 100 * 24 * 4
    assert len(sample_dataset.risk_events) >= 100


def test_reproducibility_with_seed() -> None:
    """Identical seeds yield byte-for-byte identical outputs; different seeds diverge."""
    ds_a = generate_enterprise_dataset(seed=42)
    ds_b = generate_enterprise_dataset(seed=42)
    ds_c = generate_enterprise_dataset(seed=99)

    assert ds_a == ds_b
    assert ds_a.suppliers[0] != ds_c.suppliers[0]
    assert ds_a.purchase_orders[0]["delay_days"] == ds_b.purchase_orders[0]["delay_days"]


def test_single_source_and_multi_source_materials_present(sample_dataset) -> None:
    """Verify both single-source bottleneck SKUs and multi-source SKUs exist."""
    links_by_sku: dict[str, list[dict]] = defaultdict(list)
    for link in sample_dataset.supplier_materials:
        links_by_sku[link["sku"]].append(link)

    assert len(links_by_sku) == 100
    single_source = [sku for sku, links in links_by_sku.items() if len(links) == 1]
    multi_source = [sku for sku, links in links_by_sku.items() if len(links) > 1]

    assert len(single_source) >= 15
    assert len(multi_source) >= 50

    for sku, links in links_by_sku.items():
        total_share = sum(item["allocation_share_pct"] for item in links)
        assert total_share == pytest.approx(100.0, abs=0.05), f"Bad share sum for {sku}"
        primary_count = sum(1 for item in links if item["is_primary"])
        assert primary_count == 1, f"Expected exactly 1 primary supplier for {sku}"


def test_synthetic_data_is_explicitly_labelled_simulated(sample_dataset) -> None:
    """Every generated entity is clearly marked as simulated portfolio data."""
    assert "SIMULATED" in DATASET_PROVENANCE
    assert all(s["supplier_code"].startswith("SIM-SUP-") for s in sample_dataset.suppliers)
    assert all("[Simulated]" in s["name"] for s in sample_dataset.suppliers)
    assert all(m["sku"].startswith("SIM-SKU-") for m in sample_dataset.materials)
    assert all(po["po_number"].startswith("SIM-PO-") for po in sample_dataset.purchase_orders)
    assert all(evt["event_code"].startswith("SIM-EVT-") for evt in sample_dataset.risk_events)
    assert all(evt["is_simulated"] is True for evt in sample_dataset.risk_events)


def test_realistic_delay_driver_correlations(sample_dataset) -> None:
    """Port congestion, weather, utilization, and ocean mode drive delivery delays."""
    sup_df = pd.DataFrame(sample_dataset.suppliers)[
        ["supplier_code", "capacity_utilization_pct"]
    ]
    po_df = pd.DataFrame(sample_dataset.purchase_orders)
    delivered = po_df[po_df["status"] == "delivered"].merge(
        sup_df, on="supplier_code", how="left"
    )

    assert len(delivered) >= 1900
    assert delivered["delay_days"].corr(delivered["port_congestion_index"]) > 0.15
    assert delivered["delay_days"].corr(delivered["weather_severity_index"]) > 0.10
    assert delivered["delay_days"].corr(delivered["capacity_utilization_pct"]) > 0.10

    ocean_mean = delivered.loc[delivered["transport_mode"] == "ocean", "delay_days"].mean()
    air_mean = delivered.loc[delivered["transport_mode"] == "air", "delay_days"].mean()
    assert ocean_mean > air_mean

    # On-time rate should sit in a realistic enterprise band (not 0% or 100%)
    on_time_rate = (delivered["delay_days"] <= 0).mean()
    assert 0.45 <= on_time_rate <= 0.85


def test_seeder_populates_db_and_is_idempotent(tmp_path: Path) -> None:
    """Running the seeder twice inserts all rows once and zero rows on re-run."""
    db_path = tmp_path / "seeded_test.db"
    engine = create_db_engine(database_url=f"sqlite:///{db_path.as_posix()}")
    try:
        init_db(engine)
        session_factory = create_session_factory(engine)

        # First seed
        with session_scope(session_factory) as session:
            first = seed_database(session, seed=42)
            stats_first = get_dataset_statistics(session)

        assert first.suppliers.inserted == 50
        assert first.materials.inserted == 100
        assert 150 <= first.supplier_materials.inserted <= 200
        assert first.purchase_orders.inserted == 2400
        assert first.demand_history.inserted == 9600
        assert first.risk_events.inserted == 120
        assert stats_first["demand_months_covered"] == 24
        assert stats_first["sourcing_profile"]["single_source_materials"] >= 15
        assert stats_first["sourcing_profile"]["multi_source_materials"] >= 50

        # Second seed (idempotency check)
        with session_scope(session_factory) as session:
            second = seed_database(session, seed=42)
            stats_second = get_dataset_statistics(session)

        assert second.total_inserted == 0
        assert second.suppliers.skipped == 50
        assert second.materials.skipped == 100
        assert second.purchase_orders.skipped == 2400
        assert second.demand_history.skipped == 9600
        assert second.risk_events.skipped == 120
        assert stats_second["table_counts"] == stats_first["table_counts"]
    finally:
        engine.dispose()
