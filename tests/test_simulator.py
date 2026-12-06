"""Unit tests for Phase 3 seeded MarketSimulator and shock propagation."""

from decimal import Decimal

from src.models import Rating
from src.simulator import MarketSimulator, ShockEvent, ShockType


def test_same_seed_produces_identical_paths() -> None:
    sim_a = MarketSimulator(seed=123, num_bonds=28, total_days=504)
    sim_b = MarketSimulator(seed=123, num_bonds=28, total_days=504)

    assert sim_a.current_snapshot() == sim_b.current_snapshot()
    for _ in range(504):
        snap_a = sim_a.step()
        snap_b = sim_b.step()
        assert snap_a == snap_b


def test_different_seeds_produce_different_paths() -> None:
    sim_a = MarketSimulator(seed=101, num_bonds=28, total_days=30)
    sim_b = MarketSimulator(seed=202, num_bonds=28, total_days=30)

    snaps_a = [sim_a.step() for _ in range(30)]
    snaps_b = [sim_b.step() for _ in range(30)]
    assert snaps_a[-1] != snaps_b[-1]


def test_prices_never_negative_over_504_days() -> None:
    sim = MarketSimulator(seed=42, num_bonds=28, total_days=504)
    for _ in range(504):
        snap = sim.step()
        for bond in snap.bonds.values():
            assert bond.price > 0
            assert bond.maturity > Decimal("0")


def test_shocks_propagate_to_snapshot_same_day() -> None:
    shocks = [
        ShockEvent(
            day=5,
            shock_type=ShockType.RATING_DOWNGRADE,
            target_bond_id="BOND-001",
            notches=6,
        ),
        ShockEvent(
            day=10,
            shock_type=ShockType.RATE_SPIKE,
            rate_delta=Decimal("0.02"),
        ),
        ShockEvent(
            day=12,
            shock_type=ShockType.LIQUIDITY_SQUEEZE,
            target_bond_id="BOND-002",
            duration_days=3,
        ),
        ShockEvent(
            day=15,
            shock_type=ShockType.SURPRISE_DEFAULT,
            target_bond_id="BOND-003",
        ),
    ]
    sim = MarketSimulator(seed=7, num_bonds=25, total_days=20, shocks=shocks)
    init_rating = sim.current_snapshot().bonds["BOND-001"].rating
    assert init_rating == Rating.AAA

    snap_day5 = None
    snap_day12 = None
    snap_day15_liq = None
    snap_day15_def = None
    for day in range(1, 16):
        snap = sim.step()
        if day == 5:
            snap_day5 = snap
        elif day == 12:
            snap_day12 = snap
        elif day == 15:
            snap_day15_liq = snap
            snap_day15_def = snap

    assert snap_day5 is not None
    assert snap_day5.bonds["BOND-001"].rating != Rating.AAA
    assert snap_day12 is not None
    assert snap_day12.bonds["BOND-002"].is_liquid is False
    assert snap_day15_liq is not None
    assert snap_day15_liq.bonds["BOND-002"].is_liquid is True  # Restored on day 12 + 3
    assert snap_day15_def is not None
    assert snap_day15_def.bonds["BOND-003"].rating == Rating.D
    assert snap_day15_def.bonds["BOND-003"].is_liquid is False
