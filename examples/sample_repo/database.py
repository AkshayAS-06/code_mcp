"""In-memory and SQLite persistence layer for user accounts."""

from __future__ import annotations

import sqlite3
from typing import Any


class BaseRepository:
    """Base persistence contract for domain repositories."""

    def health_check(self) -> bool:
        return True


class UserStore(BaseRepository):
    """Stores and queries user profile records in SQLite."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS users (user_id TEXT PRIMARY KEY, email TEXT, plan TEXT)"
        )

    def create_user(self, user_id: str, email: str, plan: str = "free") -> None:
        """Persist a new user record into the database."""
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO users (user_id, email, plan) VALUES (?, ?, ?)",
                (user_id, email, plan),
            )

    def fetch_user_profile(self, user_id: str) -> dict[str, Any] | None:
        """Retrieve a single user profile row by user identifier."""
        row = self.conn.execute(
            "SELECT user_id, email, plan FROM users WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        return dict(row) if row else None
