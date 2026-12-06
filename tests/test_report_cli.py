"""End-to-end CLI and reporting tests (Phase 9)."""

import json
from pathlib import Path

from typer.testing import CliRunner

from src.cli import app


def test_cli_run_end_to_end_generates_summary_chart_and_audit(tmp_path: Path) -> None:
    runner = CliRunner()
    out_dir = tmp_path / "results"
    res = runner.invoke(
        app,
        [
            "run",
            "--seed",
            "42",
            "--days",
            "30",
            "--clients",
            "10",
            "--output-dir",
            str(out_dir),
        ],
    )
    assert res.exit_code == 0, res.output
    summary_file = out_dir / "summary.json"
    chart_file = out_dir / "nav_comparison.png"
    audit_file = out_dir / "audit.db"

    assert summary_file.exists()
    assert chart_file.exists() and chart_file.stat().st_size > 1000
    assert audit_file.exists()

    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    assert summary["system"]["tradable_breaches"] == 0
    assert summary["system"]["replay_verified"] is True
    assert len(summary["clients"]) == 10
    assert "sharpe" in summary["clients"][0]
