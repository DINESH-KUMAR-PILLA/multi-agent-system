"""
Notification service.

Design principle: agents NEVER call this.
Only the Coordinator calls NotificationService, after it has
checked result.metadata.get("send_notification").

This separation means:
  - Notification logic lives in exactly one place
  - Agents are independently testable without mocking notifications
  - Switching from "log to file" to "send real email" requires
    changing only this module
"""
import json
import sqlite3
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from uuid import uuid4

import config


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class BookingNotification:
    user_id: str
    user_name: str
    user_email: str
    property_title: str
    property_address: str
    viewing_date: str
    viewing_time: str
    booking_id: str
    notification_type: str = "booking_confirmation"
    sent_at: str = ""

    def __post_init__(self):
        if not self.sent_at:
            self.sent_at = _now()


class NotificationService:
    def __init__(
        self,
        conn: sqlite3.Connection | None = None,
        log_path: str = config.NOTIFICATIONS_LOG,
    ):
        self._conn = conn
        self._log_path = log_path

    def send_booking_confirmation(self, n: BookingNotification) -> None:
        self._print_confirmation(n)
        self._write_log(n)
        if self._conn:
            self._persist(n)

    def send_cancellation_notice(self, n: BookingNotification) -> None:
        n.notification_type = "booking_cancellation"
        self._print_cancellation(n)
        self._write_log(n)
        if self._conn:
            self._persist(n)

    def send_reschedule_notice(self, n: BookingNotification) -> None:
        n.notification_type = "booking_reschedule"
        self._print_reschedule(n)
        self._write_log(n)
        if self._conn:
            self._persist(n)

    # ── Private helpers ──────────────────────────────────────────────

    def _print_confirmation(self, n: BookingNotification) -> None:
        print(
            f"\n{'='*60}\n"
            f"  BOOKING CONFIRMATION\n"
            f"{'='*60}\n"
            f"  To:       {n.user_name} <{n.user_email}>\n"
            f"  Property: {n.property_title}\n"
            f"  Address:  {n.property_address}\n"
            f"  Date:     {n.viewing_date} at {n.viewing_time}\n"
            f"  Ref:      {n.booking_id}\n"
            f"{'='*60}\n"
        )

    def _print_cancellation(self, n: BookingNotification) -> None:
        print(
            f"\n{'='*60}\n"
            f"  CANCELLATION NOTICE\n"
            f"{'='*60}\n"
            f"  To:       {n.user_name} <{n.user_email}>\n"
            f"  Property: {n.property_title}\n"
            f"  Your viewing on {n.viewing_date} at {n.viewing_time} has been cancelled.\n"
            f"  Ref:      {n.booking_id}\n"
            f"{'='*60}\n"
        )

    def _print_reschedule(self, n: BookingNotification) -> None:
        print(
            f"\n{'='*60}\n"
            f"  RESCHEDULED BOOKING\n"
            f"{'='*60}\n"
            f"  To:       {n.user_name} <{n.user_email}>\n"
            f"  Property: {n.property_title}\n"
            f"  New date: {n.viewing_date} at {n.viewing_time}\n"
            f"  Ref:      {n.booking_id}\n"
            f"{'='*60}\n"
        )

    def _write_log(self, n: BookingNotification) -> None:
        try:
            with open(self._log_path, "a") as f:
                f.write(json.dumps(asdict(n)) + "\n")
        except OSError:
            pass  # notification log write failure is non-fatal

    def _persist(self, n: BookingNotification) -> None:
        try:
            self._conn.execute(
                """INSERT INTO notifications_log (id, user_id, type, payload_json, sent_at)
                   VALUES (?,?,?,?,?)""",
                (str(uuid4()), n.user_id, n.notification_type, json.dumps(asdict(n)), n.sent_at),
            )
            self._conn.commit()
        except Exception:
            pass  # persistence failure is non-fatal for notifications
