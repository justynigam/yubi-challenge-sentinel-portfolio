"""Portfolio performance metrics, buy-and-hold baseline, Rich summary, and PNG chart."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.audit import ReplayReport
from src.compliance import compute_nav
from src.engine import DailyNavRecord, SimulationResult
from src.models import Client, MarketSnapshot


def compute_buy_and_hold_history(
    initial_clients: list[Client],
    snapshots: list[MarketSnapshot],
) -> list[DailyNavRecord]:
    """Compute daily NAVs for the exact same initial clients with zero trades."""
    records: list[DailyNavRecord] = []
    for snap in snapshots:
        for client in initial_clients:
            records.append(
                DailyNavRecord(
                    day=snap.day,
                    client_id=client.id,
                    nav=compute_nav(client, snap),
                    cash=client.cash,
                )
            )
    return records


def _client_metrics_from_nav(navs: np.ndarray, risk_free_annual: float = 0.065) -> dict[str, float]:
    """Compute total return, annualized vol, max drawdown, and Sharpe from a NAV series."""
    if len(navs) < 2 or navs[0] <= 0:
        return {"total_return": 0.0, "volatility": 0.0, "max_drawdown": 0.0, "sharpe": 0.0}

    total_ret = float((navs[-1] - navs[0]) / navs[0])
    daily_ret = np.diff(navs) / navs[:-1]
    vol = float(np.std(daily_ret, ddof=1) * np.sqrt(252.0)) if len(daily_ret) > 1 else 0.0
    ann_ret = float(np.mean(daily_ret) * 252.0)
    sharpe = (ann_ret - risk_free_annual) / vol if vol > 1e-12 else 0.0

    peaks = np.maximum.accumulate(navs)
    drawdowns = (navs - peaks) / peaks
    max_dd = float(np.min(drawdowns))  # Negative or 0.0

    return {
        "total_return": round(total_ret, 6),
        "volatility": round(vol, 6),
        "max_drawdown": round(max_dd, 6),
        "sharpe": round(sharpe, 4),
    }


def build_summary(
    *,
    result: SimulationResult,
    baseline_history: list[DailyNavRecord],
    replay_report: ReplayReport,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Aggregate per-client and system-wide metrics using Polars + NumPy."""
    managed_df = pl.DataFrame(
        [{"day": r.day, "client_id": r.client_id, "nav": r.nav} for r in result.nav_history]
    ).sort(["client_id", "day"])

    base_df = pl.DataFrame(
        [{"day": r.day, "client_id": r.client_id, "nav": r.nav} for r in baseline_history]
    ).sort(["client_id", "day"])

    client_metrics: list[dict[str, Any]] = []
    base_metrics_list: list[dict[str, float]] = []

    for client in result.final_clients:
        c_navs = (
            managed_df.filter(pl.col("client_id") == client.id)
            .get_column("nav")
            .to_numpy()
            .astype(np.float64)
        )
        b_navs = (
            base_df.filter(pl.col("client_id") == client.id)
            .get_column("nav")
            .to_numpy()
            .astype(np.float64)
        )
        m = _client_metrics_from_nav(c_navs)
        bm = _client_metrics_from_nav(b_navs)
        base_metrics_list.append(bm)
        client_metrics.append(
            {
                "client_id": client.id,
                "risk_profile": client.risk_profile.value,
                "start_nav_inr": round(float(c_navs[0]) / 100.0, 2),
                "end_nav_inr": round(float(c_navs[-1]) / 100.0, 2),
                **m,
                "baseline_return": bm["total_return"],
                "baseline_max_drawdown": bm["max_drawdown"],
            }
        )

    managed_avg_ret = float(np.mean([c["total_return"] for c in client_metrics]))
    managed_avg_dd = float(np.mean([c["max_drawdown"] for c in client_metrics]))
    managed_avg_sharpe = float(np.mean([c["sharpe"] for c in client_metrics]))
    base_avg_ret = float(np.mean([b["total_return"] for b in base_metrics_list]))
    base_avg_dd = float(np.mean([b["max_drawdown"] for b in base_metrics_list]))
    base_avg_sharpe = float(np.mean([b["sharpe"] for b in base_metrics_list]))

    return {
        "seed": result.seed,
        "total_days": result.total_days,
        "num_clients": result.num_clients,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "system": {
            "proposals_made": result.proposals_made,
            "approved_count": result.approved_count,
            "rejected_count": result.rejected_count,
            "corrective_proposals": result.corrective_proposals,
            "corrective_approved": result.corrective_approved,
            "flagged_illiquid_events": len(result.flagged_events),
            "tradable_breaches": result.tradable_breaches,
            "replay_verified": replay_report.ok,
            "replay_days_verified": replay_report.days_verified,
            "replay_executions_verified": replay_report.executions_verified,
            "rejection_counts": result.rejection_counts,
        },
        "comparison": {
            "managed_avg_return": round(managed_avg_ret, 6),
            "baseline_avg_return": round(base_avg_ret, 6),
            "managed_avg_max_drawdown": round(managed_avg_dd, 6),
            "baseline_avg_max_drawdown": round(base_avg_dd, 6),
            "managed_avg_sharpe": round(managed_avg_sharpe, 4),
            "baseline_avg_sharpe": round(base_avg_sharpe, 4),
        },
        "clients": client_metrics,
    }


def save_summary_and_chart(
    *,
    summary: dict[str, Any],
    result: SimulationResult,
    baseline_history: list[DailyNavRecord],
    output_dir: str | Path = "results",
) -> tuple[Path, Path]:
    """Write `summary.json` and `nav_comparison.png` to `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    managed_df = (
        pl.DataFrame(
            [{"day": r.day, "client_id": r.client_id, "nav": r.nav} for r in result.nav_history]
        )
        .group_by("day")
        .agg(pl.col("nav").sum().alias("total_nav"))
        .sort("day")
    )
    base_df = (
        pl.DataFrame(
            [{"day": r.day, "client_id": r.client_id, "nav": r.nav} for r in baseline_history]
        )
        .group_by("day")
        .agg(pl.col("nav").sum().alias("total_nav"))
        .sort("day")
    )

    days = managed_df.get_column("day").to_numpy()
    m_norm = managed_df.get_column("total_nav").to_numpy().astype(np.float64)
    b_norm = base_df.get_column("total_nav").to_numpy().astype(np.float64)
    m_idx = (m_norm / m_norm[0]) * 100.0
    b_idx = (b_norm / b_norm[0]) * 100.0

    chart_path = out / "nav_comparison.png"
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(days, m_idx, label="Managed Portfolio (Gate + Drift Protection)", linewidth=2.0)
    ax.plot(days, b_idx, label="Buy-and-Hold Baseline", linestyle="--", linewidth=1.6)
    ax.set_title(
        f"50-Client Aggregate NAV Index (Seed={result.seed}, {result.total_days} Trading Days)"
    )
    ax.set_xlabel("Trading Day")
    ax.set_ylabel("Indexed NAV (Day 0 = 100)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    return json_path, chart_path


def render_rich_report(summary: dict[str, Any], console: Console | None = None) -> None:
    """Print a clean Rich terminal dashboard summarizing the simulation."""
    con = console or Console()
    sys_info = summary["system"]
    comp = summary["comparison"]

    is_clean = sys_info["tradable_breaches"] == 0 and sys_info["replay_verified"]
    status_style = "green" if is_clean else "red"
    con.print(
        Panel.fit(
            f"[bold]Autonomous Portfolio Management System[/bold]  |  "
            f"Seed: {summary['seed']}  |  Days: {summary['total_days']}  |  "
            f"Clients: {summary['num_clients']}  |  Time: {summary['elapsed_seconds']}s\n"
            f"[{status_style}]Tradable Breaches: {sys_info['tradable_breaches']}  |  "
            f"Independent Replay Verified: {sys_info['replay_verified']}[/{status_style}]",
            title="Yubi Challenge P5 — Run Summary",
        )
    )

    trade_tbl = Table(title="Gate & Execution Metrics")
    trade_tbl.add_column("Metric", style="cyan")
    trade_tbl.add_column("Value", justify="right")
    trade_tbl.add_row("Proposals Made", str(sys_info["proposals_made"]))
    trade_tbl.add_row("Approved Orders", str(sys_info["approved_count"]))
    trade_tbl.add_row("Rejected Proposals", str(sys_info["rejected_count"]))
    trade_tbl.add_row("Corrective Drift Sells (Approved)", str(sys_info["corrective_approved"]))
    trade_tbl.add_row("Flagged Illiquid Events", str(sys_info["flagged_illiquid_events"]))
    trade_tbl.add_row("Executions Replayed", str(sys_info["replay_executions_verified"]))
    con.print(trade_tbl)

    if sys_info["rejection_counts"]:
        rej_tbl = Table(title="Rejections by Reason Code")
        rej_tbl.add_column("Reason Code", style="yellow")
        rej_tbl.add_column("Count", justify="right")
        for code, count in sorted(
            sys_info["rejection_counts"].items(), key=lambda x: (-x[1], x[0])
        ):
            rej_tbl.add_row(code, str(count))
        con.print(rej_tbl)

    comp_tbl = Table(title="Managed vs Buy-and-Hold Baseline (50-Client Average)")
    comp_tbl.add_column("Metric", style="magenta")
    comp_tbl.add_column("Managed", justify="right")
    comp_tbl.add_column("Buy & Hold", justify="right")
    comp_tbl.add_row(
        "Total Return",
        f"{comp['managed_avg_return'] * 100:.2f}%",
        f"{comp['baseline_avg_return'] * 100:.2f}%",
    )
    comp_tbl.add_row(
        "Max Drawdown",
        f"{comp['managed_avg_max_drawdown'] * 100:.2f}%",
        f"{comp['baseline_avg_max_drawdown'] * 100:.2f}%",
    )
    comp_tbl.add_row(
        "Sharpe Ratio",
        f"{comp['managed_avg_sharpe']:.3f}",
        f"{comp['baseline_avg_sharpe']:.3f}",
    )
    con.print(comp_tbl)
