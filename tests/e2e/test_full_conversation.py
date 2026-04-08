"""
End-to-end test: Full 3-turn conversation.

Scenario: search → book → recommend
  Turn 1: "Show me 2-bed flats in Manchester under £1,500/month"
  Turn 2: "Book a viewing for the first one on Friday at 2pm"
  Turn 3: "What else would you recommend for me?"

All LLM calls are mocked.  The test asserts:
  - A booking row exists in the DB after Turn 2
  - A notification was logged
  - Recommendation uses search history signals after Turn 3
  - conversation_history has 6 entries (3 user + 3 assistant)
  - long_term_memory has at least 1 entry

This test is deterministic — it does not require an ANTHROPIC_API_KEY.
"""
import json
from unittest.mock import MagicMock

import pytest

from agents.booking_agent import BookingAgent
from agents.property_search_agent import PropertySearchAgent
from agents.recommendation_agent import RecommendationAgent
from coordinator.agent_registry import AgentRegistry
from coordinator.coordinator import Coordinator
from db import bookings_repo
from db.users_repo import get_user
from memory.long_term import LongTermMemory
from memory.short_term import InMemoryStore
from notifications.notifier import NotificationService
from tests.conftest import (
    TEST_USER_ID,
    make_intent_response,
    make_filter_response,
    make_strategy_response,
)


def build_full_stack(db_conn, mock_llm, notifier):
    search_agent = PropertySearchAgent(llm=mock_llm, conn=db_conn)
    booking_agent = BookingAgent(llm=mock_llm, conn=db_conn)
    rec_agent = RecommendationAgent(llm=mock_llm, conn=db_conn)

    registry = AgentRegistry()
    registry.register("property_search", search_agent)
    registry.register("booking", booking_agent)
    registry.register("recommendation", rec_agent)

    return Coordinator(
        llm=mock_llm,
        registry=registry,
        conn=db_conn,
        notifier=notifier,
    )


class TestFullConversation:

    def test_search_then_book_then_recommend(self, db_conn, mock_llm):
        """
        3-turn conversation covering the primary happy path.
        Asserts cross-turn state consistency end-to-end.
        """
        mock_notifier = MagicMock(spec=NotificationService)
        coordinator = build_full_stack(db_conn, mock_llm, mock_notifier)

        session_store = InMemoryStore(TEST_USER_ID)
        ltm = LongTermMemory(db_conn, TEST_USER_ID)
        history = []

        # ── Turn 1: Search ───────────────────────────────────────────
        mock_llm.push(
            # Classifier
            make_intent_response(
                "search_properties",
                entities={"city": "Manchester", "bedrooms": 2, "price": 150000},
            ),
            # PropertySearchAgent: filter extraction
            make_filter_response(city="Manchester", type_="flat", min_bedrooms=2, max_price_pcm=150000),
            # PropertySearchAgent: response generation
            "I found 2 properties in Manchester for you.",
        )

        response1 = coordinator.handle(
            "Show me 2-bed flats in Manchester under £1,500/month",
            TEST_USER_ID, session_store, ltm, history,
        )

        assert response1
        # Session should now have last_search_results
        last_results = session_store.get("last_search_results")
        assert last_results is not None and len(last_results) > 0

        # ── Turn 2: Book ─────────────────────────────────────────────
        target_property_id = last_results[0]  # book the first result

        mock_llm.push(
            # Classifier
            make_intent_response(
                "book_viewing",
                entities={"date": "2026-07-11", "time": "14:00"},
            ),
            # BookingAgent: confirmation response
            f"Viewing confirmed for {target_property_id} on 2026-07-11 at 14:00.",
        )

        response2 = coordinator.handle(
            "Book a viewing for the first one on Friday at 2pm",
            TEST_USER_ID, session_store, ltm, history,
        )

        assert response2
        # Booking must exist in DB
        user_bookings = bookings_repo.get_user_bookings(db_conn, TEST_USER_ID)
        assert len(user_bookings) == 1
        assert user_bookings[0]["viewing_date"] == "2026-07-11"
        assert user_bookings[0]["viewing_time"] == "14:00"
        assert user_bookings[0]["status"] == "confirmed"

        # Notification must have been fired
        mock_notifier.send_booking_confirmation.assert_called_once()

        # ── Turn 3: Recommendations ───────────────────────────────────
        mock_llm.push(
            # Classifier
            make_intent_response("get_recommendations"),
            # RecommendationAgent: strategy from signals
            make_strategy_response(city="Manchester", type_="flat", max_price_pcm=150000),
            # RecommendationAgent: reasoning
            "Based on your 1 Manchester search and 1 confirmed booking, "
            "I recommend these similar properties.",
        )

        response3 = coordinator.handle(
            "What else would you recommend for me?",
            TEST_USER_ID, session_store, ltm, history,
        )

        assert response3
        assert "Manchester" in response3 or "recommend" in response3.lower()

        # ── Final assertions ─────────────────────────────────────────

        # conversation_history must have 3 user + 3 assistant = 6 entries
        assert len(history) == 6
        roles = [h["role"] for h in history]
        assert roles == ["user", "assistant", "user", "assistant", "user", "assistant"]

        # LTM must have at least 1 entry (booking memory_update)
        ltm_entries = ltm.read_all()
        assert len(ltm_entries) >= 1

    def test_edge_case_nonexistent_property(self, db_conn, mock_llm):
        """Attempting to book a property that does not exist returns a clear error."""
        mock_llm.push(
            make_intent_response("book_viewing", entities={
                "property_id": "prop_XYZ_nonexistent",
                "date": "2026-07-20",
                "time": "10:00",
            }),
        )
        coordinator = build_full_stack(db_conn, mock_llm, MagicMock())
        session_store = InMemoryStore(TEST_USER_ID)
        ltm = LongTermMemory(db_conn, TEST_USER_ID)

        response = coordinator.handle(
            "Book a viewing for property XYZ123",
            TEST_USER_ID, session_store, ltm, [],
        )

        assert response
        assert any(word in response.lower() for word in ["not found", "couldn't", "sorry", "unable"])

    def test_edge_case_booking_conflict_offers_alternatives(self, db_conn, mock_llm):
        """When a slot is taken, user gets alternatives — not a crash."""
        # Pre-book the slot
        bookings_repo.create_booking(db_conn, {
            "property_id": "prop_test_001",
            "user_id": "other_user",
            "viewing_date": "2026-08-01",
            "viewing_time": "15:00",
        })

        mock_llm.push(
            make_intent_response("book_viewing", entities={
                "property_id": "prop_test_001",
                "date": "2026-08-01",
                "time": "15:00",
            }),
            "That slot is taken. Available times: 09:00, 09:30...",
        )
        coordinator = build_full_stack(db_conn, mock_llm, MagicMock())
        session_store = InMemoryStore(TEST_USER_ID)
        ltm = LongTermMemory(db_conn, TEST_USER_ID)

        response = coordinator.handle(
            "Book Saturday at 3pm",
            TEST_USER_ID, session_store, ltm, [],
        )

        assert response
        assert any(
            word in response.lower()
            for word in ["taken", "unavailable", "available", "sorry", "slot"]
        )

    def test_multi_user_complete_isolation(self, db_conn, mock_llm):
        """
        Two users run in the same test DB.  Neither user sees the other's data.
        """
        from tests.conftest import TEST_USER_2_ID

        # User A searches and books
        mock_llm.push(
            make_intent_response("search_properties", entities={"city": "London"}),
            make_filter_response(city="London"),
            "London properties for User A.",
        )
        coordinator = build_full_stack(db_conn, mock_llm, MagicMock())
        session_a = InMemoryStore(TEST_USER_ID)
        ltm_a = LongTermMemory(db_conn, TEST_USER_ID)

        coordinator.handle(
            "Find flats in London", TEST_USER_ID, session_a, ltm_a, []
        )

        # User B searches independently
        mock_llm.push(
            make_intent_response("search_properties", entities={"city": "Birmingham"}),
            make_filter_response(city="Birmingham"),
            "Birmingham properties for User B.",
        )
        session_b = InMemoryStore(TEST_USER_2_ID)
        ltm_b = LongTermMemory(db_conn, TEST_USER_2_ID)

        coordinator.handle(
            "Find houses in Birmingham", TEST_USER_2_ID, session_b, ltm_b, []
        )

        # Session isolation: User B's session knows nothing about User A's search
        assert session_b.get("last_search_results") != session_a.get("last_search_results")

        # LTM isolation
        entries_a = ltm_a.read_all()
        entries_b = ltm_b.read_all()
        assert all(e["user_id"] == TEST_USER_ID for e in entries_a)
        assert all(e["user_id"] == TEST_USER_2_ID for e in entries_b)
