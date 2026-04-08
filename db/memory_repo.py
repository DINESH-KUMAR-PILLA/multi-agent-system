import sqlite3
from datetime import datetime, timezone
from uuid import uuid4
from typing import Optional


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_memory(
    conn: sqlite3.Connection,
    user_id: str,
    agent: str,
    key: str,
    value: str,
    source: str,
) -> None:
    """Upsert a memory entry for (user_id, agent, key)."""
    now = _now()
    existing = conn.execute(
        "SELECT id FROM long_term_memory WHERE user_id=? AND agent=? AND key=?",
        (user_id, agent, key),
    ).fetchone()

    if existing:
        conn.execute(
            "UPDATE long_term_memory SET value=?, source=?, updated_at=? WHERE id=?",
            (value, source, now, existing["id"]),
        )
    else:
        conn.execute(
            """INSERT INTO long_term_memory
                   (id, user_id, agent, key, value, source, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (str(uuid4()), user_id, agent, key, value, source, now, now),
        )
    conn.commit()


def read_memory(
    conn: sqlite3.Connection, user_id: str, agent: str, key: str
) -> Optional[str]:
    row = conn.execute(
        "SELECT value FROM long_term_memory WHERE user_id=? AND agent=? AND key=?",
        (user_id, agent, key),
    ).fetchone()
    return row["value"] if row else None


def read_all_for_user(conn: sqlite3.Connection, user_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM long_term_memory WHERE user_id=? ORDER BY agent, key",
        (user_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def read_by_agent(conn: sqlite3.Connection, user_id: str, agent: str) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM long_term_memory WHERE user_id=? AND agent=? ORDER BY key",
        (user_id, agent),
    ).fetchall()
    return [dict(r) for r in rows]
