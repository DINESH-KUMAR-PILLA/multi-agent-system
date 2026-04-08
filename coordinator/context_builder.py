"""
ContextBuilder

Assembles the session_context dict passed to each agent via AgentTask.

The context contains:
  - user_profile    : from DB (stable per session)
  - session data    : from InMemoryStore (changes each turn as agents run)
  - ltm_entries     : relevant long-term memory for this user
  - prior_results   : summaries from agents that already ran this turn

This is the ONLY place that reads from InMemoryStore and LongTermMemory
to build agent context.  Agents never hold references to these stores.
"""
import sqlite3

from coordinator.intent_classifier import IntentResult
from db import users_repo
from memory.short_term import InMemoryStore
from memory.long_term import LongTermMemory


class ContextBuilder:
    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn

    def build(
        self,
        user_id: str,
        intent_result: IntentResult,
        session_store: InMemoryStore,
        long_term_memory: LongTermMemory,
        prior_agent_results: list | None = None,
    ) -> dict:
        """
        Build a context dict for the next agent to receive.
        Called once per agent in the turn's sequence.
        """
        # User profile (loaded fresh each turn — preferences may have been updated)
        user_profile = users_repo.get_user(self._conn, user_id) or {}

        # All short-term session data
        session_data = session_store.get_all()

        # LTM entries most likely relevant to this intent
        ltm_entries = long_term_memory.read_all()

        context: dict = {
            "user_profile": user_profile,
            "session": session_data,
            "ltm": ltm_entries,
            "intent_entities": intent_result.extracted_entities,
        }

        # Threading: if a prior agent ran this turn, pass its data to the next
        if prior_agent_results:
            context["prior_results"] = [
                {
                    "agent": r.agent_name,
                    "success": r.success,
                    "data_summary": self._summarise_result_data(r),
                }
                for r in prior_agent_results
            ]

        # Convenience shortcuts used by BookingAgent
        if session_data.get("last_search_results"):
            context["last_search_results"] = session_data["last_search_results"]

        # If intent carries a property_id, pass it explicitly
        if intent_result.extracted_entities.get("property_id"):
            context["booking_property_id"] = intent_result.extracted_entities["property_id"]

        return context

    @staticmethod
    def _summarise_result_data(result) -> dict:
        """Produce a compact summary of an AgentResult for passing to the next agent."""
        data = result.data or {}
        if result.agent_name == "property_search":
            return {
                "property_ids": [p["id"] for p in data.get("properties", [])],
                "total_found": data.get("total_found", 0),
            }
        if result.agent_name == "booking":
            booking = data.get("booking")
            return {
                "action": data.get("action"),
                "booking_id": booking.get("id") if booking else None,
            }
        return {}
