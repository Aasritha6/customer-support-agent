"""Saves approved refunds in SQLite, so a charge can only be refunded once.

The primary key is (visitor_id, customer_id, charge_id). visitor_id keeps visitors of
the chat page apart; it is empty everywhere else. SQLite refuses a second row with the same key, so the check and the save are one step, even if two requests
arrive at the same time. The file survives a restart.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from models.schemas import now_iso

REFUNDS_PATH = Path(__file__).parent.parent / "data" / "refunds.db"


class RefundStore:
    def __init__(self) -> None:
        self.path = REFUNDS_PATH
        self.path.parent.mkdir(exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS visitor_refunds ("
                "visitor_id TEXT, customer_id TEXT, charge_id TEXT, amount REAL, approved_at TEXT, "
                "PRIMARY KEY (visitor_id, customer_id, charge_id))"
            )

    def record(self, customer_id: str, charge_id: str, amount: float, visitor_id: str = "") -> bool:
        """Save an approved refund. Returns False if this charge already has one."""
        with closing(sqlite3.connect(self.path)) as db, db:
            cursor = db.execute(
                "INSERT OR IGNORE INTO visitor_refunds VALUES (?, ?, ?, ?, ?)",
                (visitor_id, customer_id, charge_id, amount, now_iso()),
            )
            return cursor.rowcount == 1
