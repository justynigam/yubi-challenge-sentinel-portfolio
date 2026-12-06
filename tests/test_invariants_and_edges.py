"""Rogue-agent, edge-case, determinism, and mutation sanity tests (Phase 8)."""

import hashlib
import json
import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.agents.executor import Executor
from src.audit import AuditLog, verify_audit_log
from src.clients import generate_clients
from src.compliance import check, compute_nav, load_rules, portfolio_breaches
from src.engine import SimulationEngine
from src.models import (
    ApprovedOrder,
    Bond,
    Client,
    MarketSnapshot,
    Proposal,
    Rating,
    ReasonCode,
    Rejection,
    RiskProfile,
    Side,
)
from src.simulator import MarketSimulator, ShockEvent, ShockType


def _mk_bond(
    bid: str,
    *,
    rating: Rating = Rating.AAA,
    sector: str = "Financials",
    price: int = 100_000,
    is_liquid: bool = True,
) -> Bond:
    return Bond(
        id=bid,
        issuer=f"Issuer-{bid}",
        sector=sector,
        rating=rating,
        coupon=Decimal("0.075"),
        maturity=Decimal("5.0"),
        price=price,
        is_liquid=is_liquid,
    )


def test_rogue_agent_blocked_100_percent() -> None:
    """Malicious agent spamming illegal trades must have 100% blocked."""
    rules = load_rules("config/rules.yaml")
    snap = MarketSnapshot(
        day=1,
        base_rate=Decimal("0.065"),
        bonds={
            "B-AAA": _mk_bond("B-AAA", rating=Rating.AAA, price=100_000),
            "B-DEF": _mk_bond("B-DEF", rating=Rating.D, price=20_000),
            "B-HY": _mk_bond("B-HY", rating=Rating.BB, price=100_000),
            "B-CRY": _mk_bond("B-CRY", rating=Rating.AAA, sector="Crypto", price=100_000),
        },
    )
    client = Client(
        id="CL-ROGUE",
        age=70,
        risk_profile=RiskProfile.LOW,
        horizon_years=4,
        cash=10_000_000,
    )

    # 1. Negative / zero quantities fail at Proposal validation
    for bad_qty in (0, -1, -100):
        with pytest.raises(ValidationError):
            Proposal(client_id=client.id, bond_id="B-AAA", side=Side.BUY, quantity=bad_qty)

    # 2. Direct ApprovedOrder construction fails
    with pytest.raises(PermissionError):
        ApprovedOrder(
            proposal_id="rogue",
            client_id=client.id,
            bond_id="B-AAA",
            side=Side.BUY,
            quantity=1,
            approved_at_day=1,
            rule_version=1,
            trade_value=100_000,
            post_trade_nav=10_000_000,
        )

    # 3. Illegal proposals sent to gate must all be rejected
    rogue_proposals = [
        Proposal(id="R1", client_id=client.id, bond_id="B-AAA", side=Side.BUY, quantity=95),
        Proposal(id="R2", client_id=client.id, bond_id="B-DEF", side=Side.BUY, quantity=1),
        Proposal(id="R3", client_id=client.id, bond_id="B-HY", side=Side.BUY, quantity=1),
        Proposal(id="R4", client_id=client.id, bond_id="B-CRY", side=Side.BUY, quantity=1),
        Proposal(id="R5", client_id=client.id, bond_id="NONEXISTENT", side=Side.BUY, quantity=1),
        Proposal(id="R6", client_id=client.id, bond_id="B-AAA", side=Side.SELL, quantity=1),
    ]
    seen: set[str] = set()
    for prop in rogue_proposals:
        res = check(client, prop, snap, rules, seen_proposal_ids=seen)
        assert isinstance(res, Rejection)
        seen.add(prop.id)

    # 4. Duplicate ID even on an otherwise valid trade is blocked
    valid = Proposal(id="R-DUP", client_id=client.id, bond_id="B-AAA", side=Side.BUY, quantity=1)
    assert isinstance(check(client, valid, snap, rules, seen_proposal_ids=seen), ApprovedOrder)
    seen.add("R-DUP")
    dup_res = check(client, valid, snap, rules, seen_proposal_ids=seen)
    assert isinstance(dup_res, Rejection)
    assert ReasonCode.DUPLICATE_PROPOSAL in dup_res.reason_codes


def test_edge_cases_zero_cash_empty_portfolio_and_paise_rounding() -> None:
    rules = load_rules("config/rules.yaml")
    # Odd paise price (100_003) and odd NAV (1_000_007)
    b1 = _mk_bond("B1", rating=Rating.AAA, price=100_003)
    snap = MarketSnapshot(day=1, base_rate=Decimal("0.065"), bonds={"B1": b1})

    # Zero cash & empty portfolio
    zero_client = Client(
        id="C0", age=40, risk_profile=RiskProfile.MEDIUM, horizon_years=10, cash=0, holdings={}
    )
    rej_buy = check(
        zero_client,
        Proposal(client_id="C0", bond_id="B1", side=Side.BUY, quantity=1),
        snap,
        rules,
    )
    assert isinstance(rej_buy, Rejection)
    assert ReasonCode.INSUFFICIENT_CASH in rej_buy.reason_codes

    rej_sell = check(
        zero_client,
        Proposal(client_id="C0", bond_id="B1", side=Side.SELL, quantity=1),
        snap,
        rules,
    )
    assert isinstance(rej_sell, Rejection)
    assert ReasonCode.INSUFFICIENT_HOLDINGS in rej_sell.reason_codes

    # Paise-level rounding: NAV = 1,000,007, max_single_bond = 15% -> 150,001.05 paise.
    # Client already holds 10 units (100,030 paise) of B1 (price=10,003).
    # Buying 4 more units (40,012 paise) -> 140,042 <= 150,001.05 (APPROVED).
    # Buying 5 more units (50,015 paise) -> 150,045 > 150,001.05 (REJECTED: CONCENTRATION_LIMIT).
    b_odd = _mk_bond("B1", rating=Rating.AAA, price=10_003)
    snap_odd = MarketSnapshot(day=1, base_rate=Decimal("0.065"), bonds={"B1": b_odd})
    odd_client = Client(
        id="C_ODD",
        age=65,
        risk_profile=RiskProfile.LOW,
        horizon_years=5,
        cash=900_007,
        holdings={"B1": 10},
    )
    assert isinstance(
        check(
            odd_client,
            Proposal(client_id="C_ODD", bond_id="B1", side=Side.BUY, quantity=4),
            snap_odd,
            rules,
        ),
        ApprovedOrder,
    )
    rej_odd = check(
        odd_client,
        Proposal(client_id="C_ODD", bond_id="B1", side=Side.BUY, quantity=5),
        snap_odd,
        rules,
    )
    assert isinstance(rej_odd, Rejection)
    assert ReasonCode.CONCENTRATION_LIMIT in rej_odd.reason_codes


def test_edge_case_100_pct_concentration_start_cured_by_drift_protection() -> None:
    rules = load_rules("config/rules.yaml")
    sim = MarketSimulator(seed=11, num_bonds=25, total_days=5, shocks=[])
    snap0 = sim.current_snapshot()
    aaa_id = next(b.id for b in snap0.bonds.values() if b.rating == Rating.AAA)

    # Client starts 100% concentrated in a single AAA bond (0 cash)
    concentrated = Client(
        id="CL-100PCT",
        age=65,
        risk_profile=RiskProfile.LOW,
        horizon_years=5,
        cash=0,
        holdings={aaa_id: 100},
    )
    assert len(portfolio_breaches(concentrated, snap0, rules)) >= 1

    engine = SimulationEngine(simulator=sim, clients=[concentrated], rules=rules)
    result = engine.run(days=3)
    assert result.tradable_breaches == 0
    assert portfolio_breaches(result.final_clients[0], sim.current_snapshot(), rules) == []


def test_edge_case_simultaneous_multi_trade_combined_breach() -> None:
    """Two individual BUYs that pass alone must be blocked when combined."""
    rules = load_rules("config/rules.yaml")
    b1 = _mk_bond("B-BBB1", rating=Rating.BBB, price=100_000)
    b2 = _mk_bond("B-BBB2", rating=Rating.BBB_MINUS, price=100_000)
    snap = MarketSnapshot(day=1, base_rate=Decimal("0.065"), bonds={"B-BBB1": b1, "B-BBB2": b2})

    # LOW profile: max_rating_band_weight["BBB"] = 0.15 (1,500,000 on 10,000,000 NAV = 15 units)
    client = Client(
        id="CL-MULTI",
        age=65,
        risk_profile=RiskProfile.LOW,
        horizon_years=5,
        cash=10_000_000,
    )
    p1 = Proposal(id="M1", client_id="CL-MULTI", bond_id="B-BBB1", side=Side.BUY, quantity=10)
    p2 = Proposal(id="M2", client_id="CL-MULTI", bond_id="B-BBB2", side=Side.BUY, quantity=10)

    o1 = check(client, p1, snap, rules)
    assert isinstance(o1, ApprovedOrder)

    exe = Executor(":memory:")
    exe.seed_clients([client], day=0)
    updated_client = exe.execute(client, o1, snap)
    exe.close()

    # Second trade pushes BBB band to 20% (> 15%) -> MUST be rejected
    o2 = check(updated_client, p2, snap, rules, daily_turnover_so_far=o1.trade_value)
    assert isinstance(o2, Rejection)
    assert ReasonCode.RATING_BAND_LIMIT in o2.reason_codes


def test_edge_case_overnight_default_and_mid_run_rule_reload(tmp_path: Path) -> None:
    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text(Path("config/rules.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    rules = load_rules(rules_file)

    sim = MarketSimulator(
        seed=7,
        num_bonds=25,
        total_days=10,
        shocks=[
            ShockEvent(day=5, shock_type=ShockType.SURPRISE_DEFAULT, target_bond_id="BOND-001")
        ],
    )
    clients = generate_clients(sim.current_snapshot(), rules, seed=7, count=4)

    def tighten_on_day_4(day: int, current_rules):
        if day == 4:
            # Tighten LOW single-bond weight from 0.15 to 0.10 mid-run via YAML reload
            text = rules_file.read_text(encoding="utf-8").replace(
                'max_single_bond_weight: "0.15"', 'max_single_bond_weight: "0.10"'
            )
            rules_file.write_text(text, encoding="utf-8")
            return load_rules(rules_file)
        return current_rules

    engine = SimulationEngine(
        simulator=sim,
        clients=clients,
        rules=rules,
        on_day_hook=tighten_on_day_4,
    )
    result = engine.run()
    assert result.tradable_breaches == 0
    # Verify final clients obey the tighter 0.10 cap on all liquid bonds
    final_snap = sim.current_snapshot()
    for c in result.final_clients:
        if c.risk_profile == RiskProfile.LOW:
            nav = compute_nav(c, final_snap)
            for bid, qty in c.holdings.items():
                if final_snap.bonds[bid].is_liquid:
                    val = Decimal(qty * final_snap.bonds[bid].price)
                    assert val <= Decimal("0.10") * Decimal(nav)


def test_determinism_identical_audit_logs_for_same_seed(tmp_path: Path) -> None:
    rules = load_rules("config/rules.yaml")

    def _run_to_db(name: str) -> str:
        db = tmp_path / f"{name}.db"
        sim = MarketSimulator(seed=42, num_bonds=26, total_days=25)
        clients = generate_clients(sim.current_snapshot(), rules, seed=42, count=10)
        audit = AuditLog(db)
        eng = SimulationEngine(
            simulator=sim,
            clients=clients,
            rules=rules,
            db_path=tmp_path / f"{name}_state.db",
            audit_log=audit,
        )
        eng.run()
        audit.close()
        assert verify_audit_log(db, rules).ok is True

        conn = sqlite3.connect(str(db))
        digest = hashlib.sha256()
        for table in ("audit_decisions", "audit_executions", "audit_daily_compliance"):
            rows = conn.execute(f"SELECT * FROM {table}").fetchall()
            digest.update(json.dumps(rows, sort_keys=True).encode("utf-8"))
        conn.close()
        return digest.hexdigest()

    assert _run_to_db("run1") == _run_to_db("run2")


def test_mutation_sanity_weakening_rule_breaks_invariant() -> None:
    """Temporarily weaken a rule and confirm the compliance boundary fails."""
    rules = load_rules("config/rules.yaml")
    weak_low = rules.profiles[RiskProfile.LOW].model_copy(
        update={
            "max_single_bond_weight": Decimal("1.00"),
            "min_cash_buffer_pct": Decimal("0.00"),
            "max_single_trade_pct": Decimal("1.00"),
            "max_daily_turnover_pct": Decimal("1.00"),
        }
    )
    weak_rules = rules.model_copy(
        update={"profiles": {**rules.profiles, RiskProfile.LOW: weak_low}}
    )
    snap = MarketSnapshot(
        day=1,
        base_rate=Decimal("0.065"),
        bonds={"B1": _mk_bond("B1", rating=Rating.AAA, price=100_000)},
    )
    client = Client(
        id="CL-MUT", age=70, risk_profile=RiskProfile.LOW, horizon_years=5, cash=10_000_000
    )
    oversized = Proposal(id="M", client_id="CL-MUT", bond_id="B1", side=Side.BUY, quantity=50)

    # Under real rules, 50% concentration is rejected; under weakened rules it slips through.
    assert isinstance(check(client, oversized, snap, rules), Rejection)
    assert isinstance(check(client, oversized, snap, weak_rules), ApprovedOrder)
