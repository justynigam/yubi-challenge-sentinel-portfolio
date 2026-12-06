"""Unit tests for Phase 5 agents: Research, Strategy, Narrator, and Executor."""

from pathlib import Path

import pytest

from src.agents.executor import Executor
from src.agents.narrator import CachedLLMNarrator, DeterministicNarrator
from src.agents.research import ResearchAgent
from src.agents.strategy import StrategyAgent
from src.clients import generate_clients
from src.compliance import check, load_rules, portfolio_breaches
from src.models import ApprovedOrder, Proposal, Rejection, Side
from src.simulator import MarketSimulator


def test_executor_rejects_raw_proposal() -> None:
    rules = load_rules("config/rules.yaml")
    sim = MarketSimulator(seed=42)
    snap = sim.current_snapshot()
    client = generate_clients(snap, rules, seed=42, count=4)[0]
    bond_id = next(iter(snap.bonds))
    raw_proposal = Proposal(
        client_id=client.id,
        bond_id=bond_id,
        side=Side.BUY,
        quantity=1,
    )

    executor = Executor(":memory:")
    executor.seed_clients([client], day=0)
    with pytest.raises(TypeError, match="ApprovedOrder"):
        executor.execute(client, raw_proposal, snap)  # type: ignore[arg-type]
    executor.close()


def test_full_day_runs_for_all_50_clients() -> None:
    rules = load_rules("config/rules.yaml")
    sim = MarketSimulator(seed=42)
    snap = sim.step()
    clients = generate_clients(snap, rules, seed=42, count=50)

    research = ResearchAgent()
    strategy = StrategyAgent(rebalance_interval=1)  # Force all 50 clients active on day 1
    executor = Executor(":memory:")
    executor.seed_clients(clients, day=0)

    scores = research.score_universe(snap)
    assert len(scores) == len(snap.bonds)

    updated_clients = []
    approved_count = 0
    rejected_count = 0
    for client in clients:
        current = client
        proposals = strategy.propose_for_client(current, snap, scores)
        for prop in proposals:
            decision = check(current, prop, snap, rules)
            if isinstance(decision, ApprovedOrder):
                approved_count += 1
                current = executor.execute(current, decision, snap)
                persisted = executor.get_persisted_state(current.id)
                assert persisted == (current.cash, current.holdings)
            else:
                assert isinstance(decision, Rejection)
                rejected_count += 1
        assert portfolio_breaches(current, snap, rules) == []
        updated_clients.append(current)

    assert len(updated_clients) == 50
    assert approved_count + rejected_count > 0
    executor.close()


def test_narrator_cache_and_fallback(tmp_path: Path) -> None:
    rules = load_rules("config/rules.yaml")
    snap = MarketSimulator(seed=10).current_snapshot()
    client = generate_clients(snap, rules, seed=10, count=4)[0]
    bond = next(iter(snap.bonds.values()))
    prop = Proposal(client_id=client.id, bond_id=bond.id, side=Side.BUY, quantity=1)

    det = DeterministicNarrator().narrate(prop, bond, client)
    disabled = CachedLLMNarrator(enabled=False, cache_path=tmp_path / "cache.json")
    assert disabled.narrate(prop, bond, client) == det

    calls = 0

    def fake_llm(prompt: str) -> str:
        nonlocal calls
        calls += 1
        return "Add AAA carry for conservative income"

    cached = CachedLLMNarrator(
        enabled=True,
        cache_path=tmp_path / "cache.json",
        llm_fn=fake_llm,
    )
    first = cached.narrate(prop, bond, client)
    second = cached.narrate(prop, bond, client)
    assert first == "Add AAA carry for conservative income"
    assert second == first
    assert calls == 1  # Second call hit disk cache
