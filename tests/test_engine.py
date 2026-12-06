"""Integration tests for Phase 6 daily simulation engine and drift protection."""

import time

from src.clients import generate_clients
from src.compliance import load_rules
from src.engine import SimulationEngine
from src.models import Rating, ReasonCode
from src.simulator import MarketSimulator, ShockEvent, ShockType


def test_full_504_day_50_client_run_zero_tradable_breaches() -> None:
    rules = load_rules("config/rules.yaml")
    sim = MarketSimulator(seed=42, num_bonds=28, total_days=504)
    clients = generate_clients(sim.current_snapshot(), rules, seed=42, count=50)

    t0 = time.perf_counter()
    engine = SimulationEngine(simulator=sim, clients=clients, rules=rules)
    result = engine.run()
    elapsed = time.perf_counter() - t0

    assert result.total_days == 504
    assert result.num_clients == 50
    assert result.tradable_breaches == 0
    assert len(result.nav_history) == 505 * 50
    assert result.proposals_made > 0
    assert elapsed < 30.0  # Should finish in just a few seconds


def test_drift_protection_cures_downgrade_and_flags_illiquid_default() -> None:
    rules = load_rules("config/rules.yaml")
    sim = MarketSimulator(seed=7, num_bonds=25, total_days=20, shocks=[])
    snap0 = sim.current_snapshot()
    # Pick a BBB bond held by CL-003 (conservative archetype)
    clients = generate_clients(snap0, rules, seed=7, count=4)
    c3 = clients[2]
    bbb_held = [
        bid
        for bid in c3.holdings
        if snap0.bonds[bid].rating in (Rating.BBB_PLUS, Rating.BBB, Rating.BBB_MINUS)
    ]
    assert bbb_held, "Expected CL-003 to hold a BBB bond"
    target_bid = bbb_held[0]

    # Schedule a downgrade on day 5 (liquid -> corrective SELL cures it)
    # and an illiquid squeeze on another held bond on day 10
    other_held = [bid for bid in c3.holdings if bid != target_bid][0]
    shocks = [
        ShockEvent(
            day=5,
            shock_type=ShockType.RATING_DOWNGRADE,
            target_bond_id=target_bid,
            notches=5,
        ),
        ShockEvent(
            day=10,
            shock_type=ShockType.SURPRISE_DEFAULT,
            target_bond_id=other_held,
        ),
    ]
    sim_shocked = MarketSimulator(seed=7, num_bonds=25, total_days=15, shocks=shocks)
    engine = SimulationEngine(simulator=sim_shocked, clients=clients, rules=rules)
    result = engine.run()

    assert result.tradable_breaches == 0
    assert result.corrective_approved >= 1
    assert target_bid not in result.final_clients[2].holdings
    # Surprise default on other_held is illiquid, so it must be flagged, not hidden
    assert any(
        ev.bond_id == other_held and ev.reason_code == ReasonCode.ILLIQUID_BOND
        for ev in result.flagged_events
    )
