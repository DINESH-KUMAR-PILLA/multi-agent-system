import sqlite3
from datetime import datetime, timezone
from uuid import uuid4
from typing import Optional


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_booking(conn: sqlite3.Connection, data: dict) -> str:
    bid = str(uuid4())
    now = _now()
    conn.execute(
        """
        INSERT INTO bookings
            (id, property_id, user_id, status, viewing_date, viewing_time,
             notes, confirmed_at, created_at, updated_at)
        VALUES (?,?,?,?,?,?,?,?,?,?)
        """,
        (
            bid,
            data["property_id"],
            data["user_id"],
            "confirmed",
            data["viewing_date"],
            data["viewing_time"],
            data.get("notes"),
            now,
            now,
            now,
        ),
    )
    conn.commit()
    return bid


def get_booking_by_id(conn: sqlite3.Connection, booking_id: str) -> Optional[dict]:
    row = conn.execute(
        "SELECT * FROM bookings WHERE id = ?", (booking_id,)
    ).fetchone()
    return dict(row) if row else None


def get_user_bookings(
    conn: sqlite3.Connection,
    user_id: str,
    status: Optional[str] = None,
) -> list[dict]:
    if status:
        rows = conn.execute(
            "SELECT * FROM bookings WHERE user_id=? AND status=? ORDER BY viewing_date ASC",
            (user_id, status),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM bookings WHERE user_id=? ORDER BY viewing_date ASC",
            (user_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_latest_confirmed_booking(conn: sqlite3.Connection, user_id: str) -> Optional[dict]:
    row = conn.execute(
        """SELECT * FROM bookings
           WHERE user_id=? AND status='confirmed'
           ORDER BY created_at DESC LIMIT 1""",
        (user_id,),
    ).fetchone()
    return dict(row) if row else None


def check_conflict(
    conn: sqlite3.Connection,
    property_id: str,
    viewing_date: str,
    viewing_time: str,
    exclude_booking_id: Optional[str] = None,
) -> bool:
    """
    Return True if a confirmed booking exists for the same property/date/time.
    Slot window = exact time match (30-minute slots, enforced by convention).
    """
    sql = """
        SELECT 1 FROM bookings
        WHERE property_id=?
          AND viewing_date=?
          AND viewing_time=?
          AND status IN ('pending','confirmed')
    """
    params: list = [property_id, viewing_date, viewing_time]
    if exclude_booking_id:
        sql += " AND id != ?"
        params.append(exclude_booking_id)
    row = conn.execute(sql, params).fetchone()
    return row is not None


def get_available_slots(
    conn: sqlite3.Connection, property_id: str, viewing_date: str
) -> list[str]:
    """Return times that are NOT already booked for a property on a given date."""
    all_slots = [
        "09:00", "09:30", "10:00", "10:30", "11:00", "11:30",
        "12:00", "12:30", "13:00", "13:30", "14:00", "14:30",
        "15:00", "15:30", "16:00", "16:30", "17:00",
    ]
    rows = conn.execute(
        """SELECT viewing_time FROM bookings
           WHERE property_id=? AND viewing_date=? AND status IN ('pending','confirmed')""",
        (property_id, viewing_date),
    ).fetchall()
    taken = {r["viewing_time"] for r in rows}
    return [s for s in all_slots if s not in taken]


def update_booking_status(
    conn: sqlite3.Connection,
    booking_id: str,
    status: str,
    reason: Optional[str] = None,
) -> bool:
    now = _now()
    extra_col = ""
    extra_params: list = []

    if status == "cancelled":
        extra_col = ", cancelled_at=?, cancellation_reason=?"
        extra_params = [now, reason]
    elif status == "confirmed":
        extra_col = ", confirmed_at=?"
        extra_params = [now]

    result = conn.execute(
        f"UPDATE bookings SET status=?, updated_at=?{extra_col} WHERE id=?",
        [status, now] + extra_params + [booking_id],
    )
    conn.commit()
    return result.rowcount > 0


def reschedule_booking(
    conn: sqlite3.Connection,
    booking_id: str,
    new_date: str,
    new_time: str,
) -> bool:
    now = _now()
    result = conn.execute(
        "UPDATE bookings SET viewing_date=?, viewing_time=?, updated_at=? WHERE id=?",
        (new_date, new_time, now, booking_id),
    )
    conn.commit()
    return result.rowcount > 0
