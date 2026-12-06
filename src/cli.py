"""Typer CLI entrypoint for running the Autonomous Portfolio Management System."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated

import typer

from src.agents.narrator import CachedLLMNarrator
from src.audit import AuditLog, verify_audit_log
from src.clients import generate_clients
from src.compliance import load_rules
from src.engine import SimulationEngine
from src.report import (
    build_summary,
    compute_buy_and_hold_history,
    render_rich_report,
    save_summary_and_chart,
)
from src.simulator import MarketSimulator

app = typer.Typer(help="Autonomous Portfolio Management System (Yubi Challenge P5)")


@app.command()
def verify(
    audit_db: Annotated[
        Path, typer.Option(help="Path to SQLite audit DB.")
    ] = Path("results/audit.db"),
    rules_path: Annotated[
        Path, typer.Option(help="Path to rules YAML.")
    ] = Path("config/rules.yaml"),
) -> None:
    """Independently replay an existing audit DB and verify zero breaches."""
    rules = load_rules(rules_path)
    report = verify_audit_log(audit_db, rules)
    typer.echo(
        f"Replay OK={report.ok} | Days={report.days_verified} | "
        f"Executions={report.executions_verified} | Breaches={report.tradable_breaches}"
    )
    if not report.ok:
        for err in report.errors[:10]:
            typer.echo(f"  ERROR: {err}")
        raise typer.Exit(code=1)


@app.command()
def run(
    seed: Annotated[
        int, typer.Option(help="Random seed for market and client generation.")
    ] = 42,
    days: Annotated[
        int, typer.Option(help="Number of trading days to simulate.")
    ] = 504,
    clients: Annotated[
        int, typer.Option(help="Number of client accounts to manage.")
    ] = 50,
    rules_path: Annotated[
        Path, typer.Option(help="Path to rules YAML.")
    ] = Path("config/rules.yaml"),
    output_dir: Annotated[
        Path, typer.Option(help="Directory for reports and audit DB.")
    ] = Path("results"),
    llm_narrator: Annotated[
        bool, typer.Option(help="Enable optional cached LLM narrator.")
    ] = False,
) -> None:
    """Run the end-to-end multi-agent simulation, replay audit, and print report."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_db = output_dir / "audit.db"
    state_db = output_dir / "state.db"
    for db in (audit_db, state_db):
        if db.exists():
            db.unlink()

    rules = load_rules(rules_path)
    sim = MarketSimulator(seed=seed, num_bonds=28, total_days=days)
    init_snap = sim.current_snapshot()
    init_clients = generate_clients(init_snap, rules, seed=seed, count=clients)

    narrator = CachedLLMNarrator(
        enabled=llm_narrator,
        cache_path=output_dir / "narrator_cache.json",
    )
    audit = AuditLog(audit_db)
    engine = SimulationEngine(
        simulator=sim,
        clients=init_clients,
        rules=rules,
        db_path=state_db,
        narrator=narrator,
        audit_log=audit,
    )
    result = engine.run(days=days)
    audit.close()

    replay_report = verify_audit_log(audit_db, rules)

    # Compute buy-and-hold baseline on the exact same market path
    base_sim = MarketSimulator(seed=seed, num_bonds=28, total_days=days)
    snapshots = [base_sim.current_snapshot()] + [base_sim.step() for _ in range(days)]
    baseline_history = compute_buy_and_hold_history(init_clients, snapshots)

    elapsed = time.perf_counter() - t0
    summary = build_summary(
        result=result,
        baseline_history=baseline_history,
        replay_report=replay_report,
        elapsed_seconds=elapsed,
    )
    json_path, chart_path = save_summary_and_chart(
        summary=summary,
        result=result,
        baseline_history=baseline_history,
        output_dir=output_dir,
    )
    render_rich_report(summary)
    typer.echo(f"Saved summary: {json_path}")
    typer.echo(f"Saved chart:   {chart_path}")
    typer.echo(f"Audit DB:      {audit_db}")

    if not replay_report.ok or result.tradable_breaches > 0:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
