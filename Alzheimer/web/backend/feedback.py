"""Clinician feedback log (SQLite table next to the patient store)."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """CREATE TABLE IF NOT EXISTS clinician_feedback(
    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL)"""
FOLLOW_UP, LOGGED = "Flagged for follow-up", "Logged for review"


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.execute(SCHEMA)
    return db


def list_items(path: Path) -> list[dict]:
    with closing(_connect(path)) as db:
        rows = db.execute("SELECT id, created_at, status, payload FROM clinician_feedback "
                          "ORDER BY created_at DESC").fetchall()
    return [{**json.loads(p), "id": i, "created_at": c, "status": s} for i, c, s, p in rows]


def add(path: Path, values: dict) -> dict:
    """Store one entry; a disagreement or a clinical caveat other than MRI quality is flagged for follow-up."""
    flagged = values.get("agreement") == "Disagree" or any(t != "MRI quality" for t in values.get("tags", []))
    item = dict(id=f"feedback-{uuid.uuid4().hex}", created_at=datetime.now(timezone.utc).isoformat(),
                status=FOLLOW_UP if flagged else LOGGED)
    with closing(_connect(path)) as db, db:
        db.execute("INSERT INTO clinician_feedback(id, created_at, status, payload) VALUES (?, ?, ?, ?)",
                   (item["id"], item["created_at"], item["status"], json.dumps(values, ensure_ascii=False)))
    return {**values, **item}
