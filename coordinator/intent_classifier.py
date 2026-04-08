"""
IntentClassifier

Single responsibility: classify a user message into a structured IntentResult.

The LLM is asked to return JSON-only.  This makes the classifier:
  - Deterministic in tests (supply a JSON string, assert the parsed result)
  - Independently testable (no side effects, no DB access)
  - Traceable (reasoning field is part of the output)

On any parse failure, it falls back to intent="unknown" — the system
never crashes because a message was ambiguous.
"""
import json
import re
from dataclasses import dataclass, field

from llm.client import LLMClientProtocol, LLMError


CLASSIFIER_SYSTEM = """\
You are an intent classifier for a UK property platform.

Classify the user message into EXACTLY ONE primary intent from this list:
  search_properties         — user wants to find/browse properties
  book_viewing              — user wants to schedule a property viewing
  cancel_viewing            — user wants to cancel an existing booking
  reschedule_viewing        — user wants to change an existing booking date/time
  list_my_bookings          — user wants to see their bookings
  get_recommendations       — user wants property suggestions based on their history
  compound_search_and_book  — user wants to find AND book in one request
  compound_search_and_recommend — user wants to find AND get personalised suggestions
  get_property_details      — user wants details about a specific property
  unknown                   — none of the above

Also identify any secondary intents if the request spans multiple domains.

Extract entities (use null if not present):
  location (city name), postcode, price (integer GBP pence), bedrooms (integer),
  property_type (flat|house|studio|bungalow|any), date (ISO-8601 YYYY-MM-DD),
  time (HH:MM), property_id (if mentioned), booking_id (if mentioned)

Respond with ONLY a valid JSON object:
{
  "primary_intent": string,
  "secondary_intents": [string],
  "confidence": float (0.0-1.0),
  "extracted_entities": {
    "city": string|null,
    "postcode": string|null,
    "price": integer|null,
    "bedrooms": integer|null,
    "property_type": string|null,
    "date": string|null,
    "time": string|null,
    "property_id": string|null,
    "booking_id": string|null
  },
  "requires_multiple_agents": boolean,
  "reasoning": string
}
"""


@dataclass
class IntentResult:
    primary_intent: str
    secondary_intents: list[str] = field(default_factory=list)
    confidence: float = 0.0
    extracted_entities: dict = field(default_factory=dict)
    requires_multiple_agents: bool = False
    reasoning: str = ""

    @classmethod
    def unknown(cls, reasoning: str = "Failed to classify intent.") -> "IntentResult":
        return cls(primary_intent="unknown", reasoning=reasoning)


class IntentClassifier:
    def __init__(self, llm: LLMClientProtocol):
        self._llm = llm

    def classify(
        self, message: str, conversation_history: list[dict]
    ) -> IntentResult:
        # Include recent history for context (last 4 turns = 2 exchanges).
        # Truncate long assistant messages to avoid confusing the classifier
        # with property listing markdown that it was never designed to parse.
        context_history = conversation_history[-4:] if conversation_history else []
        trimmed_history = []
        for msg in context_history:
            if msg["role"] == "assistant" and len(msg.get("content", "")) > 200:
                trimmed_history.append({
                    "role": "assistant",
                    "content": msg["content"][:200] + "… [response truncated]",
                })
            else:
                trimmed_history.append(msg)
        messages = trimmed_history + [{"role": "user", "content": message}]

        try:
            raw = self._llm.complete(CLASSIFIER_SYSTEM, messages, max_tokens=300)
            data = _extract_json(raw)
            return IntentResult(
                primary_intent=data.get("primary_intent", "unknown"),
                secondary_intents=data.get("secondary_intents", []),
                confidence=float(data.get("confidence", 0.5)),
                extracted_entities=data.get("extracted_entities", {}),
                requires_multiple_agents=bool(data.get("requires_multiple_agents", False)),
                reasoning=data.get("reasoning", ""),
            )
        except (LLMError, json.JSONDecodeError, KeyError, ValueError):
            return IntentResult.unknown()


def _extract_json(text: str) -> dict:
    """
    Parse JSON from LLM output robustly.
    Handles: raw JSON, ```json ... ``` blocks, ``` ... ``` blocks,
    and JSON embedded anywhere in prose.
    """
    text = text.strip()
    # 1. Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # 2. Strip markdown code fence ```json ... ``` or ``` ... ```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    # 3. Find the first { ... } block in the text
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    raise json.JSONDecodeError("No valid JSON found in LLM response", text, 0)
