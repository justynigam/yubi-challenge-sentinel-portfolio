"""Unit tests for Phase 4 seeded client generator."""

from src.clients import generate_clients
from src.compliance import compute_nav, load_rules, portfolio_breaches
from src.models import RiskProfile
from src.simulator import MarketSimulator


def test_50_clients_start_compliant_and_have_expected_mix() -> None:
    rules = load_rules("config/rules.yaml")
    sim = MarketSimulator(seed=42, num_bonds=28, total_days=504)
    snap = sim.current_snapshot()
    clients = generate_clients(snap, rules, seed=42, count=50)

    assert len(clients) == 50
    profiles = [c.risk_profile for c in clients]
    assert RiskProfile.LOW in profiles
    assert RiskProfile.MEDIUM in profiles
    assert RiskProfile.HIGH in profiles

    for client in clients:
        assert portfolio_breaches(client, snap, rules) == []


def test_tricky_archetypes_present() -> None:
    rules = load_rules("config/rules.yaml")
    sim = MarketSimulator(seed=42, num_bonds=28, total_days=504)
    snap = sim.current_snapshot()
    clients = generate_clients(snap, rules, seed=42, count=50)

    # Archetype 1: CL-001 has tight cash buffer (< 15% cash)
    c1 = clients[0]
    nav1 = compute_nav(c1, snap)
    assert c1.cash / nav1 < 0.15

    # Archetype 2: CL-002 has a position close to 15% concentration
    c2 = clients[1]
    nav2 = compute_nav(c2, snap)
    max_w = max((qty * snap.bonds[bid].price) / nav2 for bid, qty in c2.holdings.items())
    assert 0.13 <= max_w <= 0.15

    # Archetype 4: CL-004 is HIGH risk with >= Rs 10 Cr NAV
    c4 = clients[3]
    assert c4.risk_profile == RiskProfile.HIGH
    assert compute_nav(c4, snap) >= 9_900_000_000


def test_client_generation_is_seed_deterministic() -> None:
    rules = load_rules("config/rules.yaml")
    snap = MarketSimulator(seed=99).current_snapshot()
    c_a = generate_clients(snap, rules, seed=99, count=50)
    c_b = generate_clients(snap, rules, seed=99, count=50)
    assert c_a == c_b
