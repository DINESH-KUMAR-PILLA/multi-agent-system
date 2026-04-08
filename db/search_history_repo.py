import json
import sqlite3
from datetime import datetime, timezone
from uuid import uuid4


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def insert_search(
    conn: sqlite3.Connection,
    user_id: str,
    query_raw: str,
    filters: dict,
    result_ids: list[str],
) -> str:
    sid = str(uuid4())
    conn.execute(
        """
        INSERT INTO search_history
            (id, user_id, query_raw, filters_json, result_ids, result_count, searched_at)
        VALUES (?,?,?,?,?,?,?)
        """,
        (
            sid,
            user_id,
            query_raw,
            json.dumps(filters),
            json.dumps(result_ids),
            len(result_ids),
            _now(),
        ),
    )
    conn.commit()
    return sid


def get_recent_searches(
    conn: sqlite3.Connection,
    user_id: str,
    limit: int = 10,
) -> list[dict]:
    rows = conn.execute(
        """SELECT * FROM search_history
           WHERE user_id=? ORDER BY searched_at DESC LIMIT ?""",
        (user_id, limit),
    ).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        d["filters"] = json.loads(d.pop("filters_json", "{}"))
        d["result_ids"] = json.loads(d.get("result_ids") or "[]")
        result.append(d)
    return result


def count_searches_in_city(conn: sqlite3.Connection, user_id: str, city: str) -> int:
    row = conn.execute(
        """SELECT COUNT(*) as cnt FROM search_history
           WHERE user_id=? AND LOWER(filters_json) LIKE LOWER(?)""",
        (user_id, f'%"city": "{city}"%'),
    ).fetchone()
    return row["cnt"] if row else 0
