import json
import sqlite3
from datetime import datetime, timezone
from typing import Optional


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_user(conn: sqlite3.Connection, user_id: str) -> Optional[dict]:
    row = conn.execute(
        "SELECT * FROM user_profiles WHERE user_id = ?", (user_id,)
    ).fetchone()
    return _row_to_dict(row) if row else None


def create_user(conn: sqlite3.Connection, data: dict) -> None:
    now = _now()
    conn.execute(
        """
        INSERT INTO user_profiles
            (user_id, name, email, preferred_cities, preferred_type,
             min_bedrooms, max_budget_pcm, max_budget_sale, lifestyle_tags,
             created_at, updated_at)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            data["user_id"],
            data["name"],
            data.get("email", f"{data['user_id']}@example.com"),
            json.dumps(data.get("preferred_cities", [])),
            data.get("preferred_type"),
            data.get("min_bedrooms"),
            data.get("max_budget_pcm"),
            data.get("max_budget_sale"),
            json.dumps(data.get("lifestyle_tags", [])),
            now,
            now,
        ),
    )
    conn.commit()


def update_user_preferences(conn: sqlite3.Connection, user_id: str, updates: dict) -> None:
    """Update select preference fields for a user."""
    now = _now()
    allowed = {
        "preferred_cities", "preferred_type", "min_bedrooms",
        "max_budget_pcm", "max_budget_sale", "lifestyle_tags",
    }
    set_clauses = []
    params = []
    for key, value in updates.items():
        if key not in allowed:
            continue
        if key in ("preferred_cities", "lifestyle_tags"):
            value = json.dumps(value)
        set_clauses.append(f"{key} = ?")
        params.append(value)

    if not set_clauses:
        return

    set_clauses.append("updated_at = ?")
    params.append(now)
    params.append(user_id)
    conn.execute(
        f"UPDATE user_profiles SET {', '.join(set_clauses)} WHERE user_id = ?",
        params,
    )
    conn.commit()


def get_or_create_user(conn: sqlite3.Connection, user_id: str, name: str = "") -> dict:
    user = get_user(conn, user_id)
    if user is None:
        create_user(conn, {
            "user_id": user_id,
            "name": name or user_id,
            "email": f"{user_id}@example.com",
        })
        user = get_user(conn, user_id)
    return user


def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["preferred_cities"] = json.loads(d.get("preferred_cities") or "[]")
    d["lifestyle_tags"] = json.loads(d.get("lifestyle_tags") or "[]")
    return d
