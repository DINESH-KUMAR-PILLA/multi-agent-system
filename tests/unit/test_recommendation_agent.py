"""
Unit tests for RecommendationAgent.

Validates:
  - Signal loading from DB (search history, bookings)
  - Strategy derivation from signals
  - Property scoring and ranking
  - Fallback when no history exists
  - Reasoning string is generated
"""
import json

import pytest

from agents.recommendation_agent import RecommendationAgent
from db import search_history_repo, bookings_repo
from models.agent_task import AgentTask
from tests.conftest import TEST_USER_ID, make_strategy_response


def make_task(db_conn, session=None):
    from db.users_repo import get_user
    user = get_user(db_conn, TEST_USER_ID) or {}
    return AgentTask(
        task_id="task_rec_test",
        agent_name="recommendation",
        user_id=TEST_USER_ID,
        intent="get_recommendations",
        raw_message="What would you recommend?",
        parameters={},
        session_context={"user_profile": user, **(session or {})},
        conversation_history=[],
    )


class TestRecommendationAgent:

    def test_recommendations_use_search_history(self, db_conn, mock_llm):
        """Agent should recommend London flats when user has London flat search history."""
        # Add search history for London flats
        search_history_repo.insert_search(
            db_conn, TEST_USER_ID, "2-bed flat London",
            {"city": "London", "type": "flat", "min_bedrooms": 2},
            ["prop_test_001"]
        )

        mock_llm.push(
            make_strategy_response(city="London", type_="flat"),
            "Based on your London flat searches, here are some recommendations.",
        )
        agent = RecommendationAgent(llm=mock_llm, conn=db_conn)
        task = make_task(db_conn)

        result = agent.execute(task)

        assert result.success is True
        recs = result.data["recommendations"]
        assert len(recs) > 0
        # Top recommendation should be the London flat
        assert any(r["city"] == "London" for r in recs)

    def test_recommendations_empty_history_returns_available_properties(self, db_conn, mock_llm):
        """With no history, agent falls back to returning available properties."""
        mock_llm.push(
            make_strategy_response(),  # no preferences
            "Here are some popular available properties.",
        )
        agent = RecommendationAgent(llm=mock_llm, conn=db_conn)
        task = make_task(db_conn)

        result = agent.execute(task)

        assert result.success is True
        # Should still return something (fallback to all available)
        assert len(result.data["recommendations"]) > 0

    def test_reasoning_string_is_non_empty(self, db_conn, mock_llm):
        """The reasoning field must always be a non-empty string."""
        mock_llm.push(
            make_strategy_response(city="Manchester"),
            "Based on your 2 Manchester searches, I recommend these properties.",
        )
        agent = RecommendationAgent(llm=mock_llm, conn=db_conn)
        task = make_task(db_conn)

        result = agent.execute(task)

        assert result.data["reasoning"]
        assert len(result.data["reasoning"]) > 0

    def test_booked_property_city_strengthens_recommendation(self, db_conn, mock_llm):
        """A user who booked in Manchester should be recommended Manchester properties."""
        bookings_repo.create_booking(db_conn, {
            "property_id": "prop_test_002",
            "user_id": TEST_USER_ID,
            "viewing_date": "2026-07-15",
            "viewing_time": "10:00",
        })

        mock_llm.push(
            make_strategy_response(city="Manchester", type_="house"),
            "Based on your booking in Manchester, here are similar properties.",
        )
        agent = RecommendationAgent(llm=mock_llm, conn=db_conn)
        task = make_task(db_conn)

        result = agent.execute(task)

        assert result.success is True
        signals = result.data["signals_used"]
        assert any("booking" in s.lower() for s in signals)

    def test_strategy_derivation_llm_failure_uses_fallback(self, db_conn, mock_llm):
        """If LLM returns bad JSON for strategy, agent falls back to profile-based strategy."""
        mock_llm.push(
            "not valid json!!!",  # bad strategy → fallback
            "Here are some recommendations.",
        )
        agent = RecommendationAgent(llm=mock_llm, conn=db_conn)
        task = make_task(db_conn)

        result = agent.execute(task)

        # Should not raise; fallback should return results from profile defaults
        assert result.success is True

    def test_recommendation_agent_reads_no_direct_agent_calls(self, db_conn, mock_llm):
        """
        RecommendationAgent must not have references to other agent classes.
        This test confirms the module only imports from db/ repos.
        """
        import inspect
        import agents.recommendation_agent as rec_module

        source = inspect.getsource(rec_module)
        # Should not import other agent classes
        assert "PropertySearchAgent" not in source
        assert "BookingAgent" not in source
        assert "from agents.property_search" not in source
        assert "from agents.booking" not in source
