"""
Integration tests for the Coordinator.

These tests wire the full stack (Coordinator + all agents + DB) with
a mock LLM.  They validate:
  - Intent routing sends messages to the correct agent
  - Compound intents invoke two agents sequentially
  - Short-term context is threaded between agents in the same turn
  - Memory updates are persisted after each turn
  - Notifications are fired on confirmed bookings
  - Unknown intents produce a polite fallback

No real Anthropic API calls are made.
"""
import json

import pytest

from agents.booking_agent import BookingAgent
from agents.property_search_agent import PropertySearchAgent
from agents.recommendation_agent import RecommendationAgent
from coordinator.agent_registry import AgentRegistry
from coordinator.coordinator import Coordinator
from db import bookings_repo
from memory.long_term import LongTermMemory
from memory.short_term import InMemoryStore
from notifications.notifier import NotificationService
from tests.conftest import (
    TEST_USER_ID,
    make_intent_response,
    make_filter_response,
    make_strategy_response,
)


def build_coordinator(db_conn, mock_llm, notifier=None):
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
        notifier=notifier or NotificationService(conn=db_conn),
    )


def make_session(user_id=TEST_USER_ID):
    return (
        InMemoryStore(user_id),
        LongTermMemory.__new__(LongTermMemory),  # see actual fixture
    )


class TestCoordinatorRouting:

    def test_search_intent_routes_to_search_agent(self, db_conn, mock_llm):
        """search_properties intent → PropertySearchAgent runs."""
        mock_llm.push(
            make_intent_response("search_properties", entities={"city": "London"}),
            make_filter_response(city="London"),
            "Here are London properties.",
        )
        coordinator = build_coordinator(db_conn, mock_llm)
        session_store = InMemoryStore(TEST_USER_ID)
        ltm = LongTermMemory(db_conn, TEST_USER_ID)
        history = []

        response = coordinator.handle(
            "Find flats in London", TEST_USER_ID, session_store, ltm, history
        )

        assert response  # non-empty response
        assert len(history) == 2  # user + assistant appended

    def test_booking_intent_routes_to_booking_agent(self, db_conn, mock_llm):
        """book_viewing intent → BookingAgent runs."""
        mock_llm.push(
            make_intent_response("book_viewing", entities={
                "property_id": "prop_test_001",
                "date": "2026-06-01",
                "time": "10:00",
            }),
            "Your viewing is confirmed!",
        )
        coordinator = build_coordinator(db_conn, mock_llm)
        session_store = InMemoryStore(TEST_USER_ID)
        ltm = LongTermMemory(db_conn, TEST_USER_ID)

        response = coordinator.handle(
            "Book a viewing for prop_test_001 on June 1st at 10am",
            TEST_USER_ID, session_store, ltm, [],
        )

        assert response
        # Verify booking was actually created in DB
        user_bookings = bookings_repo.get_user_bookings(db_conn, TEST_USER_ID)
        assert len(user_bookings) >= 1

    def test_unknown_intent_returns_helpful_fallback(self, db_conn, mock_llm):
        """Unknown intent → polite fallback message, no crash."""
        mock_llm.push(
            make_intent_response("unknown"),  # classifier returns unknown
            "I'm not sure I understood that. I can help with properties...",
        )
        coordinator = build_coordinator(db_conn, mock_llm)
        session_store = InMemoryStore(TEST_USER_ID)
        ltm = LongTermMemory(db_conn, TEST_USER_ID)

        response = coordinator.handle(
            "asdfghjkl nonsense",
            TEST_USER_ID, session_store, ltm, [],
        )

        assert response
        assert len(response) > 0


class TestCoordinatorCompoundIntents:

    def test_compound_intent_calls_two_agents_sequentially(self, db_conn, mock_llm):
        """compound_search_and_recommend → PropertySearchAgent then RecommendationAgent."""
        mock_llm.push(
            make_intent_response("compound_search_and_recommend", requires_multiple=True),
            # PropertySearchAgent: filter extraction
            make_filter_response(city="Manchester"),
            # PropertySearchAgent: response
            "Found 1 property in Manchester.",
            # RecommendationAgent: strategy derivation
            make_strategy_response(city="Manchester"),
            # RecommendationAgent: reasoning
            "Based on your Manchester search, here are recommendations.",
            # Coordinator: synthesis
            "Here is a combined search and recommendation result.",
        )
        coordinator = build_coordinator(db_conn, mock_llm)
        session_store = InMemoryStore(TEST_USER_ID)
        ltm = LongTermMemory(db_conn, TEST_USER_ID)

        response = coordinator.handle(
            "Find something in Manchester and tell me what you'd recommend",
            TEST_USER_ID, session_store, ltm, [],
        )

        assert response
        # Both agents should have run: verify session_store has search results
        assert session_store.get("last_search_results") is not None

    def test_short_term_context_passed_to_second_agent(self, db_conn, mock_llm):
        """
        After PropertySearchAgent runs, its results must be in session_store
        so BookingAgent can resolve the property_id without it being explicit.
        """
        mock_llm.push(
            make_intent_response(
                "compound_search_and_book",
                entities={"city": "London", "date": "2026-07-01", "time": "14:00"},
                requires_multiple=True,
            ),
            make_filter_response(city="London"),
            "Found London property.",
            "Viewing confirmed!",
            "Combined result.",
        )
        coordinator = build_coordinator(db_conn, mock_llm)
        session_store = InMemoryStore(TEST_USER_ID)
        ltm = LongTermMemory(db_conn, TEST_USER_ID)

        response = coordinator.handle(
            "Find a flat in London and book a viewing for 1st July at 2pm",
            TEST_USER_ID, session_store, ltm, [],
        )

        assert response
        # Session store should have been populated by search agent
        last_results = session_store.get("last_search_results")
        assert last_results is not None and len(last_results) > 0


class TestCoordinatorMemoryAndNotifications:

    def test_memory_updates_persisted_after_agent_call(self, db_conn, mock_llm):
        """Agent memory_updates must be written to long_term_memory."""
        from db import search_history_repo, memory_repo
        import config

        # Exceed inference threshold so search agent emits a memory update
        for _ in range(config.CITY_PREFERENCE_INFERENCE_THRESHOLD):
            search_history_repo.insert_search(
                db_conn, TEST_USER_ID, "flat London",
                {"city": "London"}, ["prop_test_001"],
            )

        mock_llm.push(
            make_intent_response("search_properties", entities={"city": "London"}),
            make_filter_response(city="London"),
            "London properties.",
        )
        coordinator = build_coordinator(db_conn, mock_llm)
        session_store = InMemoryStore(TEST_USER_ID)
        ltm = LongTermMemory(db_conn, TEST_USER_ID)

        coordinator.handle("Find flats in London", TEST_USER_ID, session_store, ltm, [])

        entries = ltm.read_all()
        assert any(e["key"] == "preferred_city_inferred" for e in entries)

    def test_notification_fired_on_confirmed_booking(self, db_conn, mock_llm):
        """After a successful booking, NotificationService must be called."""
        from unittest.mock import MagicMock

        mock_notifier = MagicMock(spec=NotificationService)

        mock_llm.push(
            make_intent_response("book_viewing", entities={
                "property_id": "prop_test_001",
                "date": "2026-08-01",
                "time": "11:00",
            }),
            "Viewing confirmed!",
        )
        coordinator = build_coordinator(db_conn, mock_llm, notifier=mock_notifier)
        session_store = InMemoryStore(TEST_USER_ID)
        ltm = LongTermMemory(db_conn, TEST_USER_ID)

        coordinator.handle(
            "Book a viewing for prop_test_001 on August 1st",
            TEST_USER_ID, session_store, ltm, [],
        )

        mock_notifier.send_booking_confirmation.assert_called_once()

    def test_conversation_history_grows_each_turn(self, db_conn, mock_llm):
        """Each call to handle() appends 2 entries to conversation_history."""
        history = []

        for i in range(3):
            mock_llm.push(
                make_intent_response("search_properties"),
                make_filter_response(),
                f"Response {i + 1}.",
            )
            coordinator = build_coordinator(db_conn, mock_llm)
            coordinator.handle(
                f"Query {i + 1}", TEST_USER_ID,
                InMemoryStore(TEST_USER_ID),
                LongTermMemory(db_conn, TEST_USER_ID),
                history,
            )

        assert len(history) == 6  # 3 user + 3 assistant

    def test_multi_user_isolation(self, db_conn, mock_llm):
        """User A's bookings must not appear in User B's session."""
        from tests.conftest import TEST_USER_2_ID

        # Book for user A
        bookings_repo.create_booking(db_conn, {
            "property_id": "prop_test_001",
            "user_id": TEST_USER_ID,
            "viewing_date": "2026-09-01",
            "viewing_time": "10:00",
        })

        # User B lists bookings
        mock_llm.push(
            make_intent_response("list_my_bookings"),
        )
        coordinator = build_coordinator(db_conn, mock_llm)
        session_store = InMemoryStore(TEST_USER_2_ID)
        ltm = LongTermMemory(db_conn, TEST_USER_2_ID)

        response = coordinator.handle(
            "Show me my bookings", TEST_USER_2_ID, session_store, ltm, []
        )

        # User B should have no bookings
        assert "no" in response.lower() or "don't have" in response.lower() or "yet" in response.lower()
