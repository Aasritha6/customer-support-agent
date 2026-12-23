"""Saves approved refunds in SQLite, so a charge can only be refunded once.

The primary key is (customer_id, charge_id). SQLite refuses a second row with
the same key, so the check and the save are one step, even if two requests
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
                "CREATE TABLE IF NOT EXISTS refunds ("
                "customer_id TEXT, charge_id TEXT, amount REAL, approved_at TEXT, "
                "PRIMARY KEY (customer_id, charge_id))"
            )

    def record(self, customer_id: str, charge_id: str, amount: float) -> bool:
        """Save an approved refund. Returns False if this charge already has one."""
        with closing(sqlite3.connect(self.path)) as db, db:
            cursor = db.execute(
                "INSERT OR IGNORE INTO refunds VALUES (?, ?, ?, ?)",
                (customer_id, charge_id, amount, now_iso()),
            )
            return cursor.rowcount == 1
