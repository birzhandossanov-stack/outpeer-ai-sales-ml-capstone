"""Request history in SQLite (stdlib). By default no message text is stored (decision D5)."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCHEMA_VERSION = 1
_COLUMNS = (
    "request_id", "created_at", "channel", "external_id", "text_sha256", "text_len", "text_masked", "text_raw",
    "model_id", "model_category", "model_confidence", "second_category", "margin", "known_tokens",
    "status", "category", "priority", "rules_fired", "reasons", "rules_version", "gate_version",
    "review_action", "final_category", "final_priority", "reviewer", "reviewed_at", "review_comment",
)
_DDL = f"""
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS classifications (
    request_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, channel TEXT NOT NULL, external_id TEXT,
    text_sha256 TEXT NOT NULL, text_len INTEGER NOT NULL, text_masked TEXT, text_raw TEXT,
    model_id TEXT NOT NULL, model_category TEXT NOT NULL, model_confidence REAL NOT NULL,
    second_category TEXT NOT NULL, margin REAL NOT NULL, known_tokens INTEGER NOT NULL,
    status TEXT NOT NULL, category TEXT, priority TEXT NOT NULL, rules_fired TEXT NOT NULL,
    reasons TEXT NOT NULL, rules_version TEXT NOT NULL, gate_version TEXT NOT NULL,
    review_action TEXT, final_category TEXT, final_priority TEXT, reviewer TEXT,
    reviewed_at TEXT, review_comment TEXT
);
CREATE INDEX IF NOT EXISTS ix_cls_created ON classifications(created_at);
CREATE INDEX IF NOT EXISTS ix_cls_status ON classifications(status);
CREATE INDEX IF NOT EXISTS ix_cls_external ON classifications(external_id);
"""
_PUBLIC = [c for c in _COLUMNS if c != "text_raw"]


class NotFound(KeyError):
    pass


class AlreadyReviewed(RuntimeError):
    pass


class History:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.executescript(_DDL)
            self._conn.execute("INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))

    def close(self):
        self._conn.close()

    def save(self, record: dict) -> None:
        row = {c: record.get(c) for c in _COLUMNS}
        row["rules_fired"] = json.dumps(record.get("rules_fired", []), ensure_ascii=False)
        row["reasons"] = json.dumps(record.get("reasons", []), ensure_ascii=False)
        with self._lock, self._conn:
            self._conn.execute(
                f"INSERT INTO classifications ({', '.join(_COLUMNS)}) VALUES ({', '.join('?' * len(_COLUMNS))})",
                [row[c] for c in _COLUMNS],
            )

    def _decode(self, row: sqlite3.Row) -> dict:
        data = {c: row[c] for c in _PUBLIC}
        data["rules_fired"] = json.loads(data["rules_fired"])
        data["reasons"] = json.loads(data["reasons"])
        return data

    def get(self, request_id: str) -> dict:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {', '.join(_PUBLIC)} FROM classifications WHERE request_id = ?", (request_id,)
            ).fetchone()
        if row is None:
            raise NotFound(request_id)
        return self._decode(row)

    def find_recent(self, external_id: str, text_sha256: str, hours: int = 24) -> dict | None:
        since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        with self._lock:
            row = self._conn.execute(
                f"SELECT {', '.join(_PUBLIC)} FROM classifications WHERE external_id = ? AND text_sha256 = ? "
                "AND created_at >= ? ORDER BY created_at DESC LIMIT 1", (external_id, text_sha256, since),
            ).fetchone()
        return self._decode(row) if row else None

    def list(self, status: str | None = None, limit: int = 50, offset: int = 0) -> list[dict]:
        query = f"SELECT {', '.join(_PUBLIC)} FROM classifications"
        params: list = []
        if status:
            query += " WHERE status = ?"
            params.append(status)
        query += (" ORDER BY (review_action IS NOT NULL),"
                  " CASE priority WHEN 'CRITICAL' THEN 0 WHEN 'HIGH' THEN 1 WHEN 'MEDIUM' THEN 2 ELSE 3 END,"
                  " created_at DESC LIMIT ? OFFSET ?")
        params += [limit, offset]
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [self._decode(r) for r in rows]

    def review(self, request_id: str, action: str, final_category: str | None, final_priority: str,
               reviewer: str, comment: str | None) -> dict:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT review_action FROM classifications WHERE request_id = ?", (request_id,)
            ).fetchone()
            if row is None:
                raise NotFound(request_id)
            if row["review_action"] is not None:
                raise AlreadyReviewed(request_id)
            self._conn.execute(
                "UPDATE classifications SET review_action=?, final_category=?, final_priority=?, reviewer=?, "
                "reviewed_at=?, review_comment=? WHERE request_id=?",
                (action, final_category, final_priority, reviewer, now, comment, request_id),
            )
        return self.get(request_id)

    def purge(self, older_than_days: int) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=older_than_days)).isoformat()
        with self._lock, self._conn:
            return self._conn.execute("DELETE FROM classifications WHERE created_at < ?", (cutoff,)).rowcount

    def delete(self, request_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM classifications WHERE request_id = ?", (request_id,))

    def clear(self) -> int:
        with self._lock, self._conn:
            return self._conn.execute("DELETE FROM classifications").rowcount

    def raw_text(self, request_id: str) -> str | None:
        """For tests/audit only; never exposed through the API."""
        with self._lock:
            row = self._conn.execute("SELECT text_raw FROM classifications WHERE request_id = ?", (request_id,)).fetchone()
        return row["text_raw"] if row else None


if __name__ == "__main__":
    import argparse

    from .config import load_config

    parser = argparse.ArgumentParser(description="Maintain the request history database.")
    parser.add_argument("command", choices=["purge", "clear"])
    parser.add_argument("--days", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config()
    history = History(cfg.resolve(cfg.history.db_path))
    if args.command == "purge":
        print(f"deleted: {history.purge(args.days or cfg.history.retention_days)}")
    else:
        print(f"deleted: {history.clear()}")
