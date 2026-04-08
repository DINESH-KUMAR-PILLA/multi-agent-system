"""
AgentRegistry

Maps intent labels to ordered lists of agent names, and holds agent instances.

The resolve() method is a pure dict lookup — no conditional logic.
This makes routing completely transparent: to understand what runs for
a given intent, read the INTENT_TO_AGENTS dict.  Nothing else.

Max 2 agents per turn.  This is a deliberate constraint:
  - Synthesis of 3+ agent results is exponentially harder to explain
  - Complex flows can always be broken into follow-up turns
"""
from agents.base import BaseAgent
from coordinator.intent_classifier import IntentResult


# Pure mapping: intent label → ordered list of agent names to invoke
INTENT_TO_AGENTS: dict[str, list[str]] = {
    "search_properties":              ["property_search"],
    "book_viewing":                   ["booking"],
    "cancel_viewing":                 ["booking"],
    "reschedule_viewing":             ["booking"],
    "list_my_bookings":               ["booking"],
    "get_recommendations":            ["recommendation"],
    "compound_search_and_book":       ["property_search", "booking"],
    "compound_search_and_recommend":  ["property_search", "recommendation"],
    "get_property_details":           ["property_search"],
    "unknown":                        [],
}


class AgentRegistry:
    def __init__(self):
        self._agents: dict[str, BaseAgent] = {}

    def register(self, name: str, agent: BaseAgent) -> None:
        self._agents[name] = agent

    def get(self, name: str) -> BaseAgent:
        if name not in self._agents:
            raise KeyError(f"No agent registered under '{name}'.")
        return self._agents[name]

    def resolve(self, intent_result: IntentResult) -> list[str]:
        """Return the ordered list of agent names for this intent."""
        return list(INTENT_TO_AGENTS.get(intent_result.primary_intent, []))

    def has(self, name: str) -> bool:
        return name in self._agents
