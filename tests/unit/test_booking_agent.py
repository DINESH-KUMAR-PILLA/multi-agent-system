"""
Unit tests for BookingAgent.

Tests cover all four intents: book_viewing, cancel_viewing,
reschedule_viewing, and list_my_bookings.

Multi-user isolation is validated explicitly: user A's bookings must
not be accessible or modifiable by user B.
"""
import pytest

from agents.booking_agent import BookingAgent
from db import bookings_repo
from models.agent_task import AgentTask
from tests.conftest import TEST_USER_ID, TEST_USER_2_ID


def make_task(intent, user_id=TEST_USER_ID, params=None, session=None):
    return AgentTask(
        task_id="task_booking_test",
        agent_name="booking",
        user_id=user_id,
        intent=intent,
        raw_message="test message",
        parameters=params or {},
        session_context=session or {},
        conversation_history=[],
    )


class TestBookingAgentCreate:

    def test_create_booking_success(self, db_conn, mock_llm):
        """Happy path: booking is created with status=confirmed."""
        mock_llm.push("Your viewing has been confirmed!")

        agent = BookingAgent(llm=mock_llm, conn=db_conn)
        task = make_task(
            "book_viewing",
            params={
                "property_id": "prop_test_001",
                "date": "2026-05-10",
                "time": "14:00",
            },
        )

        result = agent.execute(task)

        assert result.success is True
        assert result.data["action"] == "created"
        booking = result.data["booking"]
        assert booking["property_id"] == "prop_test_001"
        assert booking["status"] == "confirmed"
        assert booking["viewing_date"] == "2026-05-10"
        assert booking["viewing_time"] == "14:00"

    def test_create_booking_fires_notification_flag(self, db_conn, mock_llm):
        """Confirmed booking must set metadata.send_notification=True."""
        mock_llm.push("Viewing confirmed!")

        agent = BookingAgent(llm=mock_llm, conn=db_conn)
        task = make_task(
            "book_viewing",
            params={"property_id": "prop_test_001", "date": "2026-05-11", "time": "10:00"},
        )
        result = agent.execute(task)

        assert result.metadata.get("send_notification") is True

    def test_create_booking_conflict_returns_alternatives(self, db_conn, mock_llm):
        """When slot is taken, result is success=False with conflict data."""
        # Pre-insert a booking for the same slot
        bookings_repo.create_booking(db_conn, {
            "property_id": "prop_test_001",
            "user_id": TEST_USER_2_ID,
            "viewing_date": "2026-05-15",
            "viewing_time": "14:00",
        })
        mock_llm.push("Sorry, that slot is taken. Try these alternatives...")

        agent = BookingAgent(llm=mock_llm, conn=db_conn)
        task = make_task(
            "book_viewing",
            params={"property_id": "prop_test_001", "date": "2026-05-15", "time": "14:00"},
        )
        result = agent.execute(task)

        assert result.success is False
        assert result.data["action"] == "conflict"
        assert "available_slots" in result.data["conflict"]

    def test_create_booking_property_not_found(self, db_conn, mock_llm):
        """Unknown property_id returns a clear error."""
        agent = BookingAgent(llm=mock_llm, conn=db_conn)
        task = make_task(
            "book_viewing",
            params={"property_id": "prop_nonexistent", "date": "2026-05-20", "time": "11:00"},
        )
        result = agent.execute(task)

        assert result.success is False
        assert any("not found" in e.lower() for e in result.errors)

    def test_create_booking_falls_back_to_session_context(self, db_conn, mock_llm):
        """If no property_id in params, use last_search_results from session."""
        mock_llm.push("Viewing confirmed!")

        agent = BookingAgent(llm=mock_llm, conn=db_conn)
        task = make_task(
            "book_viewing",
            params={"date": "2026-05-22", "time": "09:00"},
            session={"last_search_results": ["prop_test_001"]},
        )
        result = agent.execute(task)

        assert result.success is True
        assert result.data["booking"]["property_id"] == "prop_test_001"

    def test_create_booking_missing_date_returns_error(self, db_conn, mock_llm):
        """Missing date/time should return a clear error, not raise."""
        agent = BookingAgent(llm=mock_llm, conn=db_conn)
        task = make_task(
            "book_viewing",
            params={"property_id": "prop_test_001"},
        )
        result = agent.execute(task)

        assert result.success is False
        assert len(result.errors) > 0


class TestBookingAgentCancel:

    def test_cancel_booking_success(self, db_conn, mock_llm):
        """Booking is updated to status=cancelled."""
        bid = bookings_repo.create_booking(db_conn, {
            "property_id": "prop_test_001",
            "user_id": TEST_USER_ID,
            "viewing_date": "2026-06-01",
            "viewing_time": "10:00",
        })
        agent = BookingAgent(llm=mock_llm, conn=db_conn)
        task = make_task("cancel_viewing", params={"booking_id": bid})

        result = agent.execute(task)

        assert result.success is True
        assert result.data["action"] == "cancelled"
        updated = bookings_repo.get_booking_by_id(db_conn, bid)
        assert updated["status"] == "cancelled"

    def test_cancel_wrong_user_rejected(self, db_conn, mock_llm):
        """User B cannot cancel User A's booking."""
        bid = bookings_repo.create_booking(db_conn, {
            "property_id": "prop_test_001",
            "user_id": TEST_USER_ID,
            "viewing_date": "2026-06-05",
            "viewing_time": "11:00",
        })
        agent = BookingAgent(llm=mock_llm, conn=db_conn)
        task = make_task("cancel_viewing", user_id=TEST_USER_2_ID, params={"booking_id": bid})

        result = agent.execute(task)

        assert result.success is False
        assert any("own" in e.lower() for e in result.errors)


class TestBookingAgentReschedule:

    def test_reschedule_success(self, db_conn, mock_llm):
        """Booking date and time are updated."""
        bid = bookings_repo.create_booking(db_conn, {
            "property_id": "prop_test_002",
            "user_id": TEST_USER_ID,
            "viewing_date": "2026-06-10",
            "viewing_time": "13:00",
        })
        agent = BookingAgent(llm=mock_llm, conn=db_conn)
        task = make_task(
            "reschedule_viewing",
            params={"booking_id": bid, "date": "2026-06-17", "time": "15:00"},
        )
        result = agent.execute(task)

        assert result.success is True
        assert result.data["action"] == "rescheduled"
        updated = bookings_repo.get_booking_by_id(db_conn, bid)
        assert updated["viewing_date"] == "2026-06-17"
        assert updated["viewing_time"] == "15:00"

    def test_reschedule_conflict_returns_alternatives(self, db_conn, mock_llm):
        """Conflict on new slot returns alternatives, not an exception."""
        bookings_repo.create_booking(db_conn, {
            "property_id": "prop_test_001",
            "user_id": TEST_USER_2_ID,
            "viewing_date": "2026-06-20",
            "viewing_time": "10:00",
        })
        bid = bookings_repo.create_booking(db_conn, {
            "property_id": "prop_test_001",
            "user_id": TEST_USER_ID,
            "viewing_date": "2026-06-20",
            "viewing_time": "14:00",
        })
        agent = BookingAgent(llm=mock_llm, conn=db_conn)
        task = make_task(
            "reschedule_viewing",
            params={"booking_id": bid, "date": "2026-06-20", "time": "10:00"},
        )
        result = agent.execute(task)

        assert result.success is False
        assert result.data["action"] == "conflict"


class TestBookingAgentList:

    def test_list_bookings_returns_only_users_own_bookings(self, db_conn, mock_llm):
        """User A and User B each have a booking; listing should only return their own."""
        bookings_repo.create_booking(db_conn, {
            "property_id": "prop_test_001",
            "user_id": TEST_USER_ID,
            "viewing_date": "2026-07-01",
            "viewing_time": "10:00",
        })
        bookings_repo.create_booking(db_conn, {
            "property_id": "prop_test_002",
            "user_id": TEST_USER_2_ID,
            "viewing_date": "2026-07-01",
            "viewing_time": "11:00",
        })
        agent = BookingAgent(llm=mock_llm, conn=db_conn)
        task = make_task("list_my_bookings", user_id=TEST_USER_ID)

        result = agent.execute(task)

        assert result.success is True
        bookings = result.data["bookings"]
        assert all(b["user_id"] == TEST_USER_ID for b in bookings)

    def test_list_bookings_no_bookings(self, db_conn, mock_llm):
        """User with no bookings gets a helpful message."""
        agent = BookingAgent(llm=mock_llm, conn=db_conn)
        task = make_task("list_my_bookings", user_id=TEST_USER_2_ID)

        result = agent.execute(task)

        assert result.success is True
        assert result.data["bookings"] == []
        assert "no" in result.natural_response.lower() or "don't have" in result.natural_response.lower()
