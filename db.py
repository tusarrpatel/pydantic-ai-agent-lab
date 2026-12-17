
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

# SQLite database file stored locally in the project folder (ignored by Git via *.db)
DB_PATH = Path(__file__).parent / "agent_runs.db"


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the agent_runs table if it does not already exist."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                task_name TEXT NOT NULL,
                prompt TEXT NOT NULL,
                answer TEXT NOT NULL,
                is_grounded INTEGER NOT NULL,
                sources_json TEXT NOT NULL,
                latency_ms INTEGER NOT NULL,
                requests INTEGER NOT NULL,
                tool_calls INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL
            )
            """
        )


def log_run(
    *,
    task_name: str,
    prompt: str,
    answer: str,
    is_grounded: bool,
    sources: list[str],
    latency_ms: int,
    requests: int,
    tool_calls: int,
    total_tokens: int,
    db_path: Path = DB_PATH,
) -> int:
    """Insert one completed agent execution record and return its row ID."""
    init_db(db_path)
    timestamp_utc = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO agent_runs (
                timestamp_utc, task_name, prompt, answer, is_grounded,
                sources_json, latency_ms, requests, tool_calls, total_tokens
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp_utc,
                task_name,
                prompt,
                answer,
                int(is_grounded),
                json.dumps(sources),
                latency_ms,
                requests,
                tool_calls,
                total_tokens,
            ),
        )
        return int(cursor.lastrowid)
