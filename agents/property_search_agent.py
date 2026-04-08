"""
PropertySearchAgent

Responsibility: find properties matching a user's criteria.

Flow:
  1. LLM call → extract structured filters from the NL message (JSON-only)
  2. Merge extracted filters with user profile defaults
  3. Parameterised SQL query against properties table
  4. If 0 results: relax features constraint and retry once
  5. Write search to search_history
  6. Build memory_updates (infer preferred_city if threshold reached)
  7. LLM call → generate natural language response

This agent READS from:  properties, user_profiles, search_history
This agent WRITES to:   search_history (via session repo call)
It NEVER writes to:     bookings, long_term_memory (Coordinator handles that)
"""
import json
import re
import sqlite3
from collections import Counter

from agents.base import BaseAgent
from db import properties_repo, search_history_repo
from llm.client import LLMClientProtocol, LLMError
from models.agent_task import AgentTask
from models.agent_result import AgentResult
from models.domain import Property
import config


def _extract_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    raise json.JSONDecodeError("No valid JSON found", text, 0)


FILTER_EXTRACTION_SYSTEM = """\
You are a parameter extractor for a UK property search platform.
Given a user message and their profile, extract search parameters as JSON.

Return ONLY a valid JSON object with these keys (use null for any not mentioned):
{
  "city":           string or null,
  "postcode":       string or null,
  "type":           "flat"|"house"|"studio"|"bungalow"|"any"|null,
  "min_bedrooms":   integer or null,
  "max_price_pcm":  integer (GBP pence, e.g. 150000 for £1,500) or null,
  "max_price_sale": integer (GBP pence, e.g. 50000000 for £500k) or null,
  "features":       list of strings or null,
  "is_for_sale":    boolean or null,
  "is_for_rent":    boolean or null
}

Important:
- Convert "£500k" → 50000000, "£1,500/month" → 150000
- If user says "near good schools" add "good schools" to features
- Respond with ONLY the JSON object, no other text.
"""

RESPONSE_SYSTEM = """\
You are a helpful UK estate agent assistant.
Given a list of properties and the user's search query, write a friendly,
concise response presenting the results.  Mention key details: location,
bedrooms, price, and one or two standout features.
Keep the response under 300 words. Do not make up properties — only use
what is provided.  If no results were found, say so clearly and suggest
alternatives if any were found with relaxed criteria.
"""


class PropertySearchAgent(BaseAgent):

    @property
    def name(self) -> str:
        return "property_search"

    def execute(self, task: AgentTask) -> AgentResult:
        try:
            return self._execute(task)
        except Exception as exc:
            return self._build_error_result(task, [str(exc)])

    def _execute(self, task: AgentTask) -> AgentResult:
        user_profile = task.session_context.get("user_profile", {})

        # Step 1: extract structured filters from the NL message
        filters = self._extract_filters(task.raw_message, user_profile, task.parameters)

        # Step 2: merge with profile defaults for any null fields
        filters = self._apply_profile_defaults(filters, user_profile)

        # Step 3: query the DB
        results = properties_repo.search_properties(self._conn, filters)
        relaxed = False

        # Step 3b: apply Python-level features filtering (features stored as JSON)
        required_features = [f.lower() for f in (filters.get("features") or [])]
        if required_features:
            matching = [
                p for p in results
                if all(f in [x.lower() for x in p.get("features", [])] for f in required_features)
            ]
            if matching:
                results = matching
            else:
                # Step 4: no results after features filter — relax and use all SQL results
                relaxed = True
                # results already contains the pre-feature-filter SQL results

        # Step 4: if still 0 results (no match from SQL), drop features and retry once
        if not results and filters.get("features"):
            results = properties_repo.search_properties_relaxed(self._conn, filters)
            relaxed = True

        # Step 5: write to search_history
        result_ids = [p["id"] for p in results]
        search_history_repo.insert_search(
            self._conn,
            task.user_id,
            task.raw_message,
            {k: v for k, v in filters.items() if v is not None},
            result_ids,
        )

        # Step 6: build memory updates
        memory_updates = self._build_memory_updates(task.user_id, filters, results)

        # Build short-term session updates (returned via memory_updates with special keys)
        session_updates = {
            "last_search_results": result_ids,
            "last_search_filters": filters,
        }

        # Step 7: generate natural language response
        properties = [Property.from_dict(p) for p in results]
        natural_response = self._generate_response(
            task.raw_message, properties, filters, relaxed
        )

        return AgentResult(
            task_id=task.task_id,
            agent_name=self.name,
            success=True,
            data={
                "properties": [p.__dict__ for p in properties],
                "total_found": len(properties),
                "filters_applied": filters,
                "relaxed_search": relaxed,
                "session_updates": session_updates,
            },
            natural_response=natural_response,
            memory_updates=memory_updates,
        )

    def _extract_filters(
        self, message: str, user_profile: dict, params: dict
    ) -> dict:
        """Ask LLM to extract structured search filters from the NL message."""
        # Pre-populate from coordinator-extracted params if available
        prepopulated = {}
        if params.get("city"):
            prepopulated["city"] = params["city"]
        if params.get("bedrooms"):
            prepopulated["min_bedrooms"] = params["bedrooms"]

        messages = [
            {
                "role": "user",
                "content": (
                    f"User query: {message}\n\n"
                    f"User profile: {json.dumps(user_profile)}\n\n"
                    f"Pre-extracted params: {json.dumps(prepopulated)}"
                ),
            }
        ]
        try:
            raw = self._llm.complete(FILTER_EXTRACTION_SYSTEM, messages, max_tokens=256)
            filters = _extract_json(raw)
        except (LLMError, json.JSONDecodeError):
            # Fallback: use whatever the coordinator extracted
            filters = {}

        # Merge: explicit LLM output wins; fill in from prepopulated only if null
        for key, val in prepopulated.items():
            if not filters.get(key):
                filters[key] = val

        return filters

    def _apply_profile_defaults(self, filters: dict, profile: dict) -> dict:
        """Fill null filter fields from the user's stated preferences."""
        if not filters.get("city") and profile.get("preferred_cities"):
            cities = profile["preferred_cities"]
            if len(cities) == 1:
                filters["city"] = cities[0]
        if not filters.get("type") and profile.get("preferred_type"):
            filters["type"] = profile["preferred_type"]
        if not filters.get("min_bedrooms") and profile.get("min_bedrooms"):
            filters["min_bedrooms"] = profile["min_bedrooms"]
        if not filters.get("max_price_pcm") and profile.get("max_budget_pcm"):
            filters["max_price_pcm"] = profile["max_budget_pcm"]
        return filters

    def _build_memory_updates(
        self, user_id: str, filters: dict, results: list[dict]
    ) -> list[dict]:
        updates = []
        city = filters.get("city")
        if city:
            count = search_history_repo.count_searches_in_city(self._conn, user_id, city)
            if count >= config.CITY_PREFERENCE_INFERENCE_THRESHOLD:
                updates.append({
                    "agent": self.name,
                    "key": "preferred_city_inferred",
                    "value": city,
                    "source": "inferred",
                })
        if filters.get("type") and filters["type"] != "any":
            updates.append({
                "agent": self.name,
                "key": "preferred_type_inferred",
                "value": filters["type"],
                "source": "inferred",
            })
        return updates

    def _generate_response(
        self,
        query: str,
        properties: list[Property],
        filters: dict,
        relaxed: bool,
    ) -> str:
        if not properties:
            return (
                f"I couldn't find any properties matching your criteria. "
                f"You might want to try adjusting your budget or location."
            )

        summaries = "\n\n".join(p.to_summary() for p in properties[:5])
        relaxed_note = (
            "\n\n(Note: I relaxed the features filter to find these results.)"
            if relaxed else ""
        )

        messages = [
            {
                "role": "user",
                "content": (
                    f"User searched for: {query}\n\n"
                    f"Properties found ({len(properties)} total):\n\n{summaries}"
                    f"{relaxed_note}"
                ),
            }
        ]
        try:
            return self._llm.complete(RESPONSE_SYSTEM, messages, max_tokens=400)
        except LLMError:
            # Fallback: plain list
            lines = [f"I found {len(properties)} propert{'y' if len(properties)==1 else 'ies'}:"]
            for p in properties[:5]:
                lines.append(f"  • {p.title} — {p.price_pcm_display} ({p.city})")
            return "\n".join(lines)
