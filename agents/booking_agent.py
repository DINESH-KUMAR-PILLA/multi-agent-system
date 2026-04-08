"""
BookingAgent

Responsibility: all viewing appointment management.

Supported intents (branch inside execute):
  book_viewing        — create a new confirmed booking
  cancel_viewing      — cancel an existing booking
  reschedule_viewing  — change date/time of an existing booking
  list_my_bookings    — return all bookings for the user

Conflict handling:
  - Exact time-slot conflict → success=False, data.conflict with alternatives
  - Agents NEVER fire NotificationService.  They set metadata.send_notification=True.
    The Coordinator reads this flag and fires the notification.

This agent READS from:  properties, bookings, user_profiles
This agent WRITES to:   bookings
"""
import json
import sqlite3
from datetime import datetime, timedelta

from agents.base import BaseAgent
from db import bookings_repo, properties_repo
from llm.client import LLMClientProtocol, LLMError
from models.agent_task import AgentTask
from models.agent_result import AgentResult
from models.domain import Booking, Property


BOOKING_RESPONSE_SYSTEM = """\
You are a friendly UK estate agent assistant confirming a property viewing.
Write a short (2-3 sentence) confirmation message for the user.
Include the property name, date, time, and booking reference.
Be warm but professional. Respond in plain text only.
"""

CONFLICT_RESPONSE_SYSTEM = """\
You are a UK estate agent assistant.  A requested viewing slot is already taken.
Write a helpful message explaining the conflict and listing the alternative slots
provided.  Keep it under 100 words.  Respond in plain text only.
"""


class BookingAgent(BaseAgent):

    @property
    def name(self) -> str:
        return "booking"

    def execute(self, task: AgentTask) -> AgentResult:
        try:
            return self._dispatch(task)
        except Exception as exc:
            return self._build_error_result(task, [str(exc)])

    def _dispatch(self, task: AgentTask) -> AgentResult:
        intent = task.intent
        if intent in ("book_viewing", "compound_search_and_book"):
            return self._book_viewing(task)
        elif intent == "cancel_viewing":
            return self._cancel_viewing(task)
        elif intent == "reschedule_viewing":
            return self._reschedule_viewing(task)
        elif intent == "list_my_bookings":
            return self._list_bookings(task)
        else:
            return self._build_error_result(
                task, [f"BookingAgent does not handle intent '{intent}'."]
            )

    # ── book_viewing ────────────────────────────────────────────────

    def _book_viewing(self, task: AgentTask) -> AgentResult:
        params = task.parameters or {}
        session = task.session_context

        # Resolve property_id: from params, then from session (last search result)
        raw_property_id = (
            params.get("property_id")
            or session.get("booking_property_id")
        )

        # If we have an ID from the LLM, validate it exists in the DB.
        # If it doesn't exist (LLM hallucinated a name like "camden_flat"),
        # try to fuzzy-match it against the last search results by title keyword.
        property_id = None
        last_results = session.get("last_search_results", [])

        if raw_property_id:
            candidate = properties_repo.get_property_by_id(self._conn, raw_property_id)
            if candidate:
                property_id = raw_property_id
            else:
                # Fuzzy match: find the best match in last_search_results by title
                keyword = raw_property_id.replace("_", " ").replace("-", " ").lower()
                for pid in last_results:
                    prop = properties_repo.get_property_by_id(self._conn, pid)
                    if prop and any(w in prop["title"].lower() for w in keyword.split() if len(w) > 2):
                        property_id = pid
                        break

        # Final fallback: use first result from last search
        if not property_id and last_results:
            property_id = last_results[0]

        if not property_id:
            return self._build_error_result(
                task,
                ["I couldn't identify which property you'd like to book. "
                 "Please specify a property ID or search first."],
            )

        # Validate property exists
        prop_data = properties_repo.get_property_by_id(self._conn, property_id)
        if not prop_data:
            return self._build_error_result(
                task,
                [f"Property '{property_id}' was not found. Please check the property ID."],
            )

        viewing_date = params.get("date") or params.get("viewing_date")
        viewing_time = params.get("time") or params.get("viewing_time")

        if not viewing_date or not viewing_time:
            return self._build_error_result(
                task,
                ["Please provide a date and time for the viewing."],
            )

        # Normalise date/time
        viewing_date = self._normalise_date(viewing_date)
        viewing_time = self._normalise_time(viewing_time)

        # Check conflict
        if bookings_repo.check_conflict(self._conn, property_id, viewing_date, viewing_time):
            available = bookings_repo.get_available_slots(self._conn, property_id, viewing_date)
            conflict_data = {
                "requested_date": viewing_date,
                "requested_time": viewing_time,
                "available_slots": available[:5],
            }
            response = self._conflict_response(prop_data["title"], conflict_data)
            return AgentResult(
                task_id=task.task_id,
                agent_name=self.name,
                success=False,
                data={"booking": None, "action": "conflict", "conflict": conflict_data},
                natural_response=response,
                errors=["Requested time slot is unavailable."],
            )

        # Create booking
        booking_id = bookings_repo.create_booking(self._conn, {
            "property_id": property_id,
            "user_id": task.user_id,
            "viewing_date": viewing_date,
            "viewing_time": viewing_time,
        })
        booking_data = bookings_repo.get_booking_by_id(self._conn, booking_id)
        prop = Property.from_dict(prop_data)

        natural_response = self._confirmation_response(prop, booking_data)

        return AgentResult(
            task_id=task.task_id,
            agent_name=self.name,
            success=True,
            data={
                "booking": booking_data,
                "action": "created",
                "property": prop_data,
            },
            natural_response=natural_response,
            memory_updates=[
                {
                    "agent": self.name,
                    "key": "last_booked_property_id",
                    "value": property_id,
                    "source": "explicit",
                }
            ],
            metadata={
                "send_notification": True,
                "notification_data": {
                    "property_title": prop.title,
                    "property_address": prop.address,
                    "viewing_date": viewing_date,
                    "viewing_time": viewing_time,
                    "booking_id": booking_id,
                },
            },
        )

    # ── cancel_viewing ───────────────────────────────────────────────

    def _cancel_viewing(self, task: AgentTask) -> AgentResult:
        booking_id = task.parameters.get("booking_id")
        if not booking_id:
            booking = bookings_repo.get_latest_confirmed_booking(
                self._conn, task.user_id
            )
            if not booking:
                return self._build_error_result(
                    task, ["No confirmed bookings found to cancel."]
                )
            booking_id = booking["id"]

        booking = bookings_repo.get_booking_by_id(self._conn, booking_id)
        if not booking:
            return self._build_error_result(
                task, [f"Booking '{booking_id}' not found."]
            )
        if booking["user_id"] != task.user_id:
            return self._build_error_result(
                task, ["You can only cancel your own bookings."]
            )
        if booking["status"] in ("cancelled", "completed"):
            return self._build_error_result(
                task, [f"Booking is already {booking['status']}."]
            )

        reason = task.parameters.get("reason", "Cancelled by user")
        bookings_repo.update_booking_status(
            self._conn, booking_id, "cancelled", reason
        )
        prop_data = properties_repo.get_property_by_id(self._conn, booking["property_id"])
        prop_title = prop_data["title"] if prop_data else booking["property_id"]

        return AgentResult(
            task_id=task.task_id,
            agent_name=self.name,
            success=True,
            data={"booking": booking, "action": "cancelled"},
            natural_response=(
                f"Your viewing for {prop_title} on {booking['viewing_date']} "
                f"at {booking['viewing_time']} has been cancelled."
            ),
            metadata={
                "send_notification": True,
                "notification_data": {
                    "property_title": prop_title,
                    "property_address": prop_data.get("address", "") if prop_data else "",
                    "viewing_date": booking["viewing_date"],
                    "viewing_time": booking["viewing_time"],
                    "booking_id": booking_id,
                    "type": "cancellation",
                },
            },
        )

    # ── reschedule_viewing ───────────────────────────────────────────

    def _reschedule_viewing(self, task: AgentTask) -> AgentResult:
        booking_id = task.parameters.get("booking_id")
        new_date = task.parameters.get("date") or task.parameters.get("new_date")
        new_time = task.parameters.get("time") or task.parameters.get("new_time")

        if not booking_id:
            booking = bookings_repo.get_latest_confirmed_booking(
                self._conn, task.user_id
            )
            if not booking:
                return self._build_error_result(
                    task, ["No confirmed bookings found to reschedule."]
                )
            booking_id = booking["id"]

        booking = bookings_repo.get_booking_by_id(self._conn, booking_id)
        if not booking:
            return self._build_error_result(task, [f"Booking '{booking_id}' not found."])
        if booking["user_id"] != task.user_id:
            return self._build_error_result(task, ["You can only reschedule your own bookings."])

        if not new_date or not new_time:
            return self._build_error_result(
                task, ["Please provide a new date and time for the rescheduled viewing."]
            )

        new_date = self._normalise_date(new_date)
        new_time = self._normalise_time(new_time)

        if bookings_repo.check_conflict(
            self._conn, booking["property_id"], new_date, new_time, exclude_booking_id=booking_id
        ):
            available = bookings_repo.get_available_slots(
                self._conn, booking["property_id"], new_date
            )
            return AgentResult(
                task_id=task.task_id,
                agent_name=self.name,
                success=False,
                data={"booking": booking, "action": "conflict",
                      "conflict": {"available_slots": available[:5]}},
                natural_response=(
                    f"Sorry, {new_date} at {new_time} is already taken. "
                    f"Available slots: {', '.join(available[:5]) or 'none on that day'}."
                ),
                errors=["New time slot is unavailable."],
            )

        bookings_repo.reschedule_booking(self._conn, booking_id, new_date, new_time)
        prop_data = properties_repo.get_property_by_id(self._conn, booking["property_id"])
        prop_title = prop_data["title"] if prop_data else booking["property_id"]

        return AgentResult(
            task_id=task.task_id,
            agent_name=self.name,
            success=True,
            data={"booking": {**booking, "viewing_date": new_date, "viewing_time": new_time},
                  "action": "rescheduled"},
            natural_response=(
                f"Your viewing for {prop_title} has been rescheduled to "
                f"{new_date} at {new_time}. Booking ref: {booking_id}."
            ),
            metadata={
                "send_notification": True,
                "notification_data": {
                    "property_title": prop_title,
                    "property_address": prop_data.get("address", "") if prop_data else "",
                    "viewing_date": new_date,
                    "viewing_time": new_time,
                    "booking_id": booking_id,
                    "type": "reschedule",
                },
            },
        )

    # ── list_my_bookings ─────────────────────────────────────────────

    def _list_bookings(self, task: AgentTask) -> AgentResult:
        bookings = bookings_repo.get_user_bookings(self._conn, task.user_id)
        if not bookings:
            return AgentResult(
                task_id=task.task_id,
                agent_name=self.name,
                success=True,
                data={"bookings": [], "action": "list"},
                natural_response="You don't have any bookings yet.",
            )

        lines = ["Here are your bookings:\n"]
        for b in bookings:
            prop = properties_repo.get_property_by_id(self._conn, b["property_id"])
            title = prop["title"] if prop else b["property_id"]
            lines.append(
                f"  [{b['status'].upper()}] {title}\n"
                f"   {b['viewing_date']} at {b['viewing_time']}  (ref: {b['id'][:8]}...)"
            )

        return AgentResult(
            task_id=task.task_id,
            agent_name=self.name,
            success=True,
            data={"bookings": bookings, "action": "list"},
            natural_response="\n".join(lines),
        )

    # ── Helpers ──────────────────────────────────────────────────────

    def _confirmation_response(self, prop: Property, booking: dict) -> str:
        messages = [
            {
                "role": "user",
                "content": (
                    f"Property: {prop.title}\n"
                    f"Address: {prop.address}\n"
                    f"Viewing date: {booking['viewing_date']}\n"
                    f"Viewing time: {booking['viewing_time']}\n"
                    f"Booking reference: {booking['id']}"
                ),
            }
        ]
        try:
            return self._llm.complete(BOOKING_RESPONSE_SYSTEM, messages, max_tokens=150)
        except LLMError:
            return (
                f"Viewing booked! {prop.title} on {booking['viewing_date']} "
                f"at {booking['viewing_time']}. Ref: {booking['id'][:8]}."
            )

    def _conflict_response(self, property_title: str, conflict: dict) -> str:
        slots_text = ", ".join(conflict.get("available_slots", []))
        messages = [
            {
                "role": "user",
                "content": (
                    f"Property: {property_title}\n"
                    f"Requested: {conflict['requested_date']} at {conflict['requested_time']}\n"
                    f"Available alternatives: {slots_text or 'none on that day'}"
                ),
            }
        ]
        try:
            return self._llm.complete(CONFLICT_RESPONSE_SYSTEM, messages, max_tokens=120)
        except LLMError:
            return (
                f"Sorry, {conflict['requested_time']} on {conflict['requested_date']} "
                f"is already booked. Available slots: {slots_text or 'none on that day'}."
            )

    @staticmethod
    def _normalise_date(date_str: str) -> str:
        """Accept ISO-8601 date strings; pass through others unchanged."""
        if not date_str:
            return date_str
        # Strip time portion if present
        return date_str.split("T")[0].strip()

    @staticmethod
    def _normalise_time(time_str: str) -> str:
        """Normalise to HH:MM format."""
        if not time_str:
            return time_str
        time_str = time_str.strip()
        if ":" in time_str:
            parts = time_str.split(":")
            return f"{int(parts[0]):02d}:{parts[1][:2]}"
        return time_str
