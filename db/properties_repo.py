import json
import sqlite3
from datetime import datetime, timezone
from uuid import uuid4
from typing import Optional


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def insert_property(conn: sqlite3.Connection, data: dict) -> str:
    pid = data.get("id", str(uuid4()))
    now = _now()
    conn.execute(
        """
        INSERT INTO properties
            (id, title, address, city, postcode, type, bedrooms, bathrooms,
             price_pcm, price_sale, is_for_sale, is_for_rent,
             description, features, status, created_at, updated_at)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            pid,
            data["title"],
            data["address"],
            data["city"],
            data["postcode"],
            data["type"],
            data["bedrooms"],
            data["bathrooms"],
            data["price_pcm"],
            data.get("price_sale"),
            int(data.get("is_for_sale", False)),
            int(data.get("is_for_rent", True)),
            data.get("description", ""),
            json.dumps(data.get("features", [])),
            data.get("status", "available"),
            now,
            now,
        ),
    )
    conn.commit()
    return pid


def get_property_by_id(conn: sqlite3.Connection, property_id: str) -> Optional[dict]:
    row = conn.execute(
        "SELECT * FROM properties WHERE id = ?", (property_id,)
    ).fetchone()
    return _row_to_dict(row) if row else None


def search_properties(conn: sqlite3.Connection, filters: dict) -> list[dict]:
    """
    Build a parameterised query from the filter dict.  All filters are optional.
    filters keys: city, postcode, type, min_bedrooms, max_price_pcm, max_price_sale,
                  features (list[str]), is_for_sale, is_for_rent, status
    """
    clauses = ["status = 'available'"]
    params: list = []

    if filters.get("city"):
        clauses.append("LOWER(city) = LOWER(?)")
        params.append(filters["city"])

    if filters.get("postcode"):
        clauses.append("LOWER(postcode) LIKE LOWER(?)")
        params.append(f"{filters['postcode']}%")

    if filters.get("type") and filters["type"] != "any":
        clauses.append("type = ?")
        params.append(filters["type"])

    if filters.get("min_bedrooms"):
        clauses.append("bedrooms >= ?")
        params.append(int(filters["min_bedrooms"]))

    if filters.get("max_price_pcm"):
        clauses.append("price_pcm <= ? AND is_for_rent = 1")
        params.append(int(filters["max_price_pcm"]))

    if filters.get("max_price_sale"):
        clauses.append("price_sale <= ? AND is_for_sale = 1")
        params.append(int(filters["max_price_sale"]))

    if filters.get("is_for_sale") is True:
        clauses.append("is_for_sale = 1")

    if filters.get("is_for_rent") is True:
        clauses.append("is_for_rent = 1")

    sql = f"SELECT * FROM properties WHERE {' AND '.join(clauses)} ORDER BY price_pcm ASC LIMIT 20"
    rows = conn.execute(sql, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def search_properties_relaxed(conn: sqlite3.Connection, filters: dict) -> list[dict]:
    """Same as search_properties but drops the features constraint (already applied in-app)."""
    relaxed = {k: v for k, v in filters.items() if k != "features"}
    return search_properties(conn, relaxed)


def get_available_properties(conn: sqlite3.Connection, city: Optional[str] = None) -> list[dict]:
    if city:
        rows = conn.execute(
            "SELECT * FROM properties WHERE status='available' AND LOWER(city)=LOWER(?) ORDER BY price_pcm ASC",
            (city,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM properties WHERE status='available' ORDER BY price_pcm ASC LIMIT 20"
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["features"] = json.loads(d.get("features") or "[]")
    d["is_for_sale"] = bool(d["is_for_sale"])
    d["is_for_rent"] = bool(d["is_for_rent"])
    return d
