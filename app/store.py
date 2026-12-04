"""Keep the original evidence and the review decision in one SQLite record."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path


class ReviewConflict(Exception):
    """The record's state no longer allows this review."""


class Store:
    def __init__(self, path: Path):
        self.path = path

    def connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS evaluations (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    snapshot TEXT NOT NULL,
                    review TEXT
                )
            """)

    def save(self, record: dict):
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT INTO evaluations (id, status, snapshot) VALUES (?, ?, ?)",
                (record["id"], record["status"], json.dumps(record)),
            )

    @staticmethod
    def read(db, record_id):
        row = db.execute(
            "SELECT snapshot, status, review FROM evaluations WHERE id = ?", (record_id,)
        ).fetchone()
        if row is None:
            raise KeyError(record_id)
        snapshot, status, review = row
        return dict(json.loads(snapshot), status=status, review=json.loads(review) if review else None)

    def get(self, record_id):
        with closing(self.connect()) as db:
            return self.read(db, record_id)

    def review(self, record_id, decision):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current = self.read(db, record_id)["status"]
            allowed = {"pending_review"}
            if decision["action"] == "reject":
                allowed.add("insufficient_evidence")
            if current not in allowed:
                raise ReviewConflict(current)
            new_status = {"approve": "approved", "reject": "rejected"}[decision["action"]]
            db.execute(
                "UPDATE evaluations SET status = ?, review = ? WHERE id = ?",
                (new_status, json.dumps(decision), record_id),
            )
            return self.read(db, record_id)
