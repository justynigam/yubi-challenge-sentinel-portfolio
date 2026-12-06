"""Executor: applies ONLY Compliance-Gate-approved orders atomically in SQLite."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from src.models import ApprovedOrder, Client, MarketSnapshot, Side


class Executor:
    """Executes `ApprovedOrder` objects atomically against SQLite client state."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._conn = sqlite3.connect(str(db_path))
        if str(db_path) != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS client_state (
                client_id TEXT PRIMARY KEY,
                cash INTEGER NOT NULL,
                holdings_json TEXT NOT NULL,
                updated_day INTEGER NOT NULL
            )
            """
        )
        self._conn.commit()

    def seed_clients(self, clients: list[Client], day: int = 0) -> None:
        """Persist initial client states inside a single transaction."""
        with self._conn:
            for client in clients:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO client_state
                        (client_id, cash, holdings_json, updated_day)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        client.id,
                        client.cash,
                        json.dumps(client.holdings, sort_keys=True),
                        day,
                    ),
                )

    def execute(
        self,
        client: Client,
        order: ApprovedOrder,
        snapshot: MarketSnapshot,
    ) -> Client:
        """Apply an `ApprovedOrder` atomically; reject any non-ApprovedOrder at runtime."""
        if not isinstance(order, ApprovedOrder):
            raise TypeError(
                f"Executor accepts ONLY ApprovedOrder, got {type(order).__name__}"
            )
        if order.client_id != client.id:
            raise ValueError(
                f"Order client_id {order.client_id} does not match client {client.id}"
            )
        bond = snapshot.bonds.get(order.bond_id)
        if bond is None:
            raise ValueError(f"Order bond_id {order.bond_id} missing from snapshot")

        trade_value = order.quantity * bond.price
        new_holdings = dict(client.holdings)
        current_qty = new_holdings.get(order.bond_id, 0)

        if order.side == Side.BUY:
            if trade_value > client.cash:
                raise ValueError("Insufficient cash during execution")
            new_cash = client.cash - trade_value
            new_holdings[order.bond_id] = current_qty + order.quantity
        else:
            if order.quantity > current_qty:
                raise ValueError("Insufficient holdings during execution")
            new_cash = client.cash + trade_value
            rem = current_qty - order.quantity
            if rem == 0:
                new_holdings.pop(order.bond_id, None)
            else:
                new_holdings[order.bond_id] = rem

        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO client_state (client_id, cash, holdings_json, updated_day)
                VALUES (?, ?, ?, ?)
                """,
                (
                    client.id,
                    new_cash,
                    json.dumps(new_holdings, sort_keys=True),
                    snapshot.day,
                ),
            )

        return client.model_copy(update={"cash": new_cash, "holdings": new_holdings})

    def get_persisted_state(self, client_id: str) -> tuple[int, dict[str, int]] | None:
        """Read persisted (cash, holdings) from SQLite for verification."""
        row = self._conn.execute(
            "SELECT cash, holdings_json FROM client_state WHERE client_id = ?",
            (client_id,),
        ).fetchone()
        if row is None:
            return None
        return int(row[0]), json.loads(row[1])

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()
