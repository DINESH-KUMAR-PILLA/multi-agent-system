"""
Unit tests for PropertySearchAgent.

All LLM calls are mocked — the agent is tested against a real in-memory SQLite DB.
This validates:
  - Filter extraction and application
  - DB queries return correct rows
  - 0-result fallback (feature relaxation)
  - search_history is written
  - memory_updates are produced correctly
"""
import json

import pytest

from agents.property_search_agent import PropertySearchAgent
from db import search_history_repo
from models.agent_task import AgentTask
from tests.conftest import make_filter_response, TEST_USER_ID


def make_task(db_conn, mock_llm, message="Find me a 2-bed flat in London", **kwargs):
    from db.users_repo import get_user
    user = get_user(db_conn, TEST_USER_ID) or {}
    return AgentTask(
        task_id="task_test_001",
        agent_name="property_search",
        user_id=TEST_USER_ID,
        intent="search_properties",
        raw_message=message,
        parameters=kwargs.get("parameters", {}),
        session_context={"user_profile": user},
        conversation_history=[],
    )


class TestPropertySearchAgent:

    def test_search_by_city_returns_matching_properties(self, db_conn, mock_llm):
        """Filter by city=London should return only London properties."""
        mock_llm.push(
            make_filter_response(city="London", type_="flat", min_bedrooms=2),
            "Here are 1 properties in London.",
        )
        agent = PropertySearchAgent(llm=mock_llm, conn=db_conn)
        task = make_task(db_conn, mock_llm)

        result = agent.execute(task)

        assert result.success is True
        assert result.data["total_found"] == 1
        props = result.data["properties"]
        assert all(p["city"] == "London" for p in props)
        assert props[0]["id"] == "prop_test_001"

    def test_search_with_no_matches_returns_empty(self, db_conn, mock_llm):
        """Search for a city with no properties returns 0 results gracefully."""
        mock_llm.push(
            make_filter_response(city="Edinburgh"),
            "No properties found.",
        )
        agent = PropertySearchAgent(llm=mock_llm, conn=db_conn)
        task = make_task(db_conn, mock_llm, message="Find flats in Edinburgh")

        result = agent.execute(task)

        assert result.success is True
        assert result.data["total_found"] == 0
        assert "couldn't find" in result.natural_response.lower()

    def test_search_no_results_relaxes_features(self, db_conn, mock_llm):
        """When 0 results with features, agent retries without features."""
        # Filter with features that match nothing
        mock_llm.push(
            json.dumps({
                "city": "London",
                "postcode": None,
                "type": "flat",
                "min_bedrooms": 2,
                "max_price_pcm": None,
                "max_price_sale": None,
                "features": ["rooftop-terrace"],  # not in seed data
                "is_for_sale": None,
                "is_for_rent": True,
            }),
            "Found 1 property after relaxing the features requirement.",
        )
        agent = PropertySearchAgent(llm=mock_llm, conn=db_conn)
        task = make_task(db_conn, mock_llm, message="2-bed flat London with rooftop terrace")

        result = agent.execute(task)

        assert result.success is True
        # Relaxed search should still find the London flat
        assert result.data["total_found"] >= 1
        assert result.data["relaxed_search"] is True

    def test_search_writes_to_search_history(self, db_conn, mock_llm):
        """A successful search must insert a row into search_history."""
        mock_llm.push(
            make_filter_response(city="Manchester"),
            "Found properties in Manchester.",
        )
        agent = PropertySearchAgent(llm=mock_llm, conn=db_conn)
        task = make_task(db_conn, mock_llm, message="Houses in Manchester")

        agent.execute(task)

        history = search_history_repo.get_recent_searches(db_conn, TEST_USER_ID, limit=5)
        assert len(history) >= 1
        assert any("Manchester" in str(h["filters"]) for h in history)

    def test_search_sets_session_updates(self, db_conn, mock_llm):
        """Result must include session_updates with last_search_results key."""
        mock_llm.push(
            make_filter_response(city="London"),
            "Here are London properties.",
        )
        agent = PropertySearchAgent(llm=mock_llm, conn=db_conn)
        task = make_task(db_conn, mock_llm)

        result = agent.execute(task)

        session_updates = result.data.get("session_updates", {})
        assert "last_search_results" in session_updates
        assert isinstance(session_updates["last_search_results"], list)

    def test_search_infers_city_preference_after_threshold(self, db_conn, mock_llm):
        """
        After searching the same city >= THRESHOLD times, memory_updates should
        include a preferred_city_inferred entry.
        """
        from db import search_history_repo
        import config

        # Pre-insert searches to hit the threshold
        for _ in range(config.CITY_PREFERENCE_INFERENCE_THRESHOLD):
            search_history_repo.insert_search(
                db_conn, TEST_USER_ID, "flat in London",
                {"city": "London"}, ["prop_test_001"]
            )

        mock_llm.push(
            make_filter_response(city="London"),
            "London properties.",
        )
        agent = PropertySearchAgent(llm=mock_llm, conn=db_conn)
        task = make_task(db_conn, mock_llm)

        result = agent.execute(task)

        inferred = [u for u in result.memory_updates if u["key"] == "preferred_city_inferred"]
        assert len(inferred) == 1
        assert inferred[0]["value"] == "London"
        assert inferred[0]["source"] == "inferred"

    def test_llm_failure_returns_fallback_response(self, db_conn, mock_llm):
        """If LLM fails during filter extraction, agent falls back gracefully."""
        from llm.client import LLMError
        from unittest.mock import patch, MagicMock

        mock_llm.push("not valid json !!!")  # bad JSON → triggers fallback
        # Second call for response generation also fails
        mock_llm.push("not valid json !!!")

        agent = PropertySearchAgent(llm=mock_llm, conn=db_conn)
        task = make_task(db_conn, mock_llm)

        result = agent.execute(task)

        # Should not raise; may return 0 or more results depending on fallback
        assert result.success is True  # fallback still returns a result
