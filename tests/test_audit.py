"""Tests for Phase 7 append-only SQLite audit log and independent replay verifier."""

import sqlite3
from pathlib import Path

from src.audit import AuditLog, verify_audit_log
from src.clients import generate_clients
from src.compliance import load_rules
from src.engine import SimulationEngine
from src.simulator import MarketSimulator


def test_replay_verifier_confirms_zero_breaches(tmp_path: Path) -> None:
    rules = load_rules("config/rules.yaml")
    db_path = tmp_path / "audit.db"
    sim = MarketSimulator(seed=42, num_bonds=26, total_days=30)
    clients = generate_clients(sim.current_snapshot(), rules, seed=42, count=10)

    audit = AuditLog(db_path)
    engine = SimulationEngine(
        simulator=sim,
        clients=clients,
        rules=rules,
        db_path=tmp_path / "state.db",
        audit_log=audit,
    )
    result = engine.run()
    audit.close()

    assert result.tradable_breaches == 0
    report = verify_audit_log(db_path, rules)
    assert report.ok is True
    assert report.days_verified == 31  # Day 0 + 30 trading days
    assert report.tradable_breaches == 0
    assert report.executions_verified == result.approved_count
    assert report.errors == []


def test_replay_verifier_detects_tampered_log_entry(tmp_path: Path) -> None:
    rules = load_rules("config/rules.yaml")
    db_path = tmp_path / "audit_tamper.db"
    sim = MarketSimulator(seed=42, num_bonds=26, total_days=20)
    clients = generate_clients(sim.current_snapshot(), rules, seed=42, count=10)

    audit = AuditLog(db_path)
    engine = SimulationEngine(
        simulator=sim,
        clients=clients,
        rules=rules,
        db_path=tmp_path / "state.db",
        audit_log=audit,
    )
    engine.run()
    audit.close()

    # Deliberately tamper with a logged cash balance in audit_daily_compliance
    conn = sqlite3.connect(str(db_path))
    conn.execute("UPDATE audit_daily_compliance SET cash = cash + 999999 WHERE day = 5")
    conn.commit()
    conn.close()

    report = verify_audit_log(db_path, rules)
    assert report.ok is False
    assert any("state mismatch" in err for err in report.errors)
