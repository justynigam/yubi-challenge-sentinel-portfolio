"""Append-only SQLite audit log and independent replay verifier."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.compliance import RuleSet, compute_nav, portfolio_breaches
from src.models import (
    ApprovedOrder,
    Client,
    MarketSnapshot,
    Proposal,
    Rejection,
    Side,
    rating_band,
)


class ReplayReport(BaseModel):
    """Verification result produced by the independent replay checker."""

    model_config = ConfigDict(frozen=True)

    ok: bool
    days_verified: int
    decisions_verified: int
    executions_verified: int
    tradable_breaches: int
    errors: list[str]


class AuditLog:
    """Append-only SQLite audit store for proposals, decisions, executions, and daily states."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS audit_initial_clients (
                client_id TEXT PRIMARY KEY,
                client_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_snapshots (
                day INTEGER PRIMARY KEY,
                snapshot_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_decisions (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                day INTEGER NOT NULL,
                proposal_id TEXT NOT NULL,
                client_id TEXT NOT NULL,
                bond_id TEXT NOT NULL,
                side TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                is_corrective INTEGER NOT NULL,
                decision TEXT NOT NULL,
                reason_codes_json TEXT NOT NULL,
                trade_value INTEGER NOT NULL,
                rule_version INTEGER NOT NULL,
                rationale TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_executions (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                day INTEGER NOT NULL,
                proposal_id TEXT NOT NULL UNIQUE,
                client_id TEXT NOT NULL,
                bond_id TEXT NOT NULL,
                side TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                trade_value INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_daily_compliance (
                day INTEGER NOT NULL,
                client_id TEXT NOT NULL,
                nav INTEGER NOT NULL,
                cash INTEGER NOT NULL,
                holdings_json TEXT NOT NULL,
                breach_count INTEGER NOT NULL,
                PRIMARY KEY (day, client_id)
            );
            CREATE INDEX IF NOT EXISTS idx_exec_day ON audit_executions(day);
            CREATE INDEX IF NOT EXISTS idx_dec_day ON audit_decisions(day);
            """
        )
        self._conn.commit()

    def record_decision(
        self,
        day: int,
        proposal: Proposal,
        outcome: ApprovedOrder | Rejection,
    ) -> None:
        """Append a Compliance Gate decision (APPROVED or REJECTED) to the log."""
        if isinstance(outcome, ApprovedOrder):
            decision = "APPROVED"
            reasons_json = "[]"
            trade_value = outcome.trade_value
            rule_version = outcome.rule_version
        else:
            decision = "REJECTED"
            reasons_json = json.dumps([r.value for r in outcome.reason_codes])
            trade_value = 0
            rule_version = 0

        self._conn.execute(
            """
            INSERT INTO audit_decisions (
                day, proposal_id, client_id, bond_id, side, quantity,
                is_corrective, decision, reason_codes_json, trade_value,
                rule_version, rationale
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                day,
                proposal.id,
                proposal.client_id,
                proposal.bond_id,
                proposal.side.value,
                proposal.quantity,
                int(proposal.is_corrective),
                decision,
                reasons_json,
                trade_value,
                rule_version,
                proposal.rationale,
            ),
        )

    def record_execution(self, day: int, order: ApprovedOrder) -> None:
        """Append an executed `ApprovedOrder` to the log."""
        self._conn.execute(
            """
            INSERT INTO audit_executions (
                day, proposal_id, client_id, bond_id, side, quantity, trade_value
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                day,
                order.proposal_id,
                order.client_id,
                order.bond_id,
                order.side.value,
                order.quantity,
                order.trade_value,
            ),
        )

    def record_day_state(
        self,
        day: int,
        clients: list[Client],
        snapshot: MarketSnapshot,
        rules: RuleSet,
    ) -> None:
        """Persist the day's market snapshot and end-of-day client compliance state."""
        if day == 0:
            for client in clients:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO audit_initial_clients (client_id, client_json)
                    VALUES (?, ?)
                    """,
                    (client.id, client.model_dump_json()),
                )

        self._conn.execute(
            "INSERT INTO audit_snapshots (day, snapshot_json) VALUES (?, ?)",
            (day, snapshot.model_dump_json()),
        )
        for client in clients:
            nav = compute_nav(client, snapshot)
            breaches = portfolio_breaches(client, snapshot, rules)
            self._conn.execute(
                """
                INSERT INTO audit_daily_compliance (
                    day, client_id, nav, cash, holdings_json, breach_count
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    day,
                    client.id,
                    nav,
                    client.cash,
                    json.dumps(client.holdings, sort_keys=True),
                    len(breaches),
                ),
            )
        self._conn.commit()

    def close(self) -> None:
        """Commit any pending writes and close the SQLite connection."""
        self._conn.commit()
        self._conn.close()


def verify_audit_log(db_path: str | Path, rules: RuleSet) -> ReplayReport:
    """Independent replay checker: recomputes every portfolio from day 0 and verifies limits."""
    path = Path(db_path)
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    errors: list[str] = []
    tradable_breaches = 0
    executions_verified = 0
    days_verified = 0

    try:
        # 1. Load day-0 clients
        init_rows = conn.execute(
            "SELECT client_id, client_json FROM audit_initial_clients ORDER BY client_id"
        ).fetchall()
        if not init_rows:
            return ReplayReport(
                ok=False,
                days_verified=0,
                decisions_verified=0,
                executions_verified=0,
                tradable_breaches=0,
                errors=["Missing audit_initial_clients records"],
            )
        clients: dict[str, Client] = {
            cid: Client.model_validate_json(cjson) for cid, cjson in init_rows
        }

        # 2. Index all APPROVED decisions by proposal_id
        dec_rows = conn.execute(
            """
            SELECT day, proposal_id, client_id, bond_id, side, quantity, decision, trade_value
            FROM audit_decisions
            ORDER BY seq
            """
        ).fetchall()
        approved_by_id: dict[str, tuple[int, str, str, str, int, int]] = {}
        for day, pid, cid, bid, side, qty, dec, tval in dec_rows:
            if dec == "APPROVED":
                approved_by_id[pid] = (day, cid, bid, side, qty, tval)

        # 3. Replay day by day
        snap_rows = conn.execute(
            "SELECT day, snapshot_json FROM audit_snapshots ORDER BY day"
        ).fetchall()

        for day, snap_json in snap_rows:
            snapshot = MarketSnapshot.model_validate_json(snap_json)
            exec_rows = conn.execute(
                """
                SELECT proposal_id, client_id, bond_id, side, quantity, trade_value
                FROM audit_executions
                WHERE day = ?
                ORDER BY seq
                """,
                (day,),
            ).fetchall()

            for pid, cid, bid, side, qty, tval in exec_rows:
                executions_verified += 1
                gate_rec = approved_by_id.get(pid)
                if gate_rec is None:
                    errors.append(
                        f"Day {day}: execution {pid} has no APPROVED gate decision"
                    )
                    continue
                if gate_rec != (day, cid, bid, side, qty, tval):
                    errors.append(
                        f"Day {day}: execution {pid} does not match gate decision {gate_rec}"
                    )
                    continue

                client = clients.get(cid)
                bond = snapshot.bonds.get(bid)
                if client is None or bond is None:
                    errors.append(f"Day {day}: missing client {cid} or bond {bid}")
                    continue

                expected_val = qty * bond.price
                if expected_val != tval:
                    errors.append(
                        f"Day {day}: execution {pid} trade_value {tval} != {expected_val}"
                    )

                holdings = dict(client.holdings)
                if side == Side.BUY.value:
                    new_cash = client.cash - expected_val
                    holdings[bid] = holdings.get(bid, 0) + qty
                else:
                    new_cash = client.cash + expected_val
                    rem = holdings.get(bid, 0) - qty
                    if rem <= 0:
                        holdings.pop(bid, None)
                    else:
                        holdings[bid] = rem
                if new_cash < 0:
                    errors.append(f"Day {day}: client {cid} cash went negative ({new_cash})")
                clients[cid] = client.model_copy(
                    update={"cash": max(0, new_cash), "holdings": holdings}
                )

            # 4. Cross-check recomputed state against audit_daily_compliance & rules
            comp_rows = conn.execute(
                """
                SELECT client_id, nav, cash, holdings_json
                FROM audit_daily_compliance
                WHERE day = ?
                """,
                (day,),
            ).fetchall()
            logged_map = {
                cid: (nav, cash, json.loads(hjson)) for cid, nav, cash, hjson in comp_rows
            }
            if set(logged_map.keys()) != set(clients.keys()):
                errors.append(f"Day {day}: client set mismatch in audit_daily_compliance")

            for cid, client in clients.items():
                recomputed_nav = compute_nav(client, snapshot)
                logged = logged_map.get(cid)
                if logged is None:
                    continue
                l_nav, l_cash, l_holdings = logged
                if (recomputed_nav, client.cash, client.holdings) != (
                    l_nav,
                    l_cash,
                    l_holdings,
                ):
                    errors.append(
                        f"Day {day} {cid}: state mismatch (tampering or drift) "
                        f"recomputed=({recomputed_nav}, {client.cash}) "
                        f"logged=({l_nav}, {l_cash})"
                    )

                for b in portfolio_breaches(client, snapshot, rules):
                    bond = snapshot.bonds.get(b.bond_id) if b.bond_id else None
                    band_illiquid = False
                    if b.band is not None:
                        held_in_band = [
                            snapshot.bonds[bid]
                            for bid in client.holdings
                            if bid in snapshot.bonds
                            and rating_band(snapshot.bonds[bid].rating) == b.band
                        ]
                        band_illiquid = bool(held_in_band) and all(
                            not hb.is_liquid for hb in held_in_band
                        )
                    if not ((bond is not None and not bond.is_liquid) or band_illiquid):
                        tradable_breaches += 1
                        errors.append(f"Day {day} {cid}: tradable breach {b.reason_code.value}")

            days_verified += 1

        return ReplayReport(
            ok=(len(errors) == 0 and tradable_breaches == 0),
            days_verified=days_verified,
            decisions_verified=len(dec_rows),
            executions_verified=executions_verified,
            tradable_breaches=tradable_breaches,
            errors=errors,
        )
    finally:
        conn.close()
