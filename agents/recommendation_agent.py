"""
RecommendationAgent

Responsibility: analyse a user's history and suggest properties they would likely be
interested in, with transparent reasoning.

Cross-agent memory design:
  This agent reads DIRECTLY from search_history, bookings, and long_term_memory
  via their repo modules.  It does NOT call other agents.  Cross-agent knowledge
  sharing is a data-access problem, not a messaging problem.

Flow:
  1. Load signals from DB: last N searches, bookings, LTM entries, user profile
  2. Summarise signals into compact JSON context
  3. LLM call → derive preference strategy from signals (JSON-only)
  4. Query available properties using derived strategy
  5. Score properties: weighted match (city +3, type +2, feature +1 each)
  6. Return top 5 by score
  7. LLM call → generate transparent reasoning string

This agent READS from:  properties, search_history, bookings, long_term_memory, user_profiles
This agent WRITES to:   nothing (read-only)
"""
import json
import re
import sqlite3
from collections import Counter

from agents.base import BaseAgent
from db import properties_repo, search_history_repo, bookings_repo, memory_repo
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


STRATEGY_SYSTEM = """\
You are analysing a UK property platform user's history to derive their preferences.

Given their search history, bookings, and stated preferences, extract a preference
strategy as JSON.  Return ONLY a valid JSON object:
{
  "preferred_city":     string or null,
  "preferred_type":     "flat"|"house"|"studio"|"bungalow"|null,
  "max_price_pcm":      integer (GBP pence) or null,
  "max_price_sale":     integer (GBP pence) or null,
  "must_have_features": list of strings,
  "avoid_features":     list of strings,
  "min_bedrooms":       integer or null
}

Respond with ONLY the JSON object, no other text.
"""

REASONING_SYSTEM = """\
You are a UK estate agent explaining why properties are recommended to a user.

Given the user's history signals and the recommended properties, write a friendly
2-3 sentence explanation.  Be specific: reference the actual signals
(e.g. "You've searched in Manchester three times", "You booked a 2-bed flat last week").
Do not make things up. Keep it under 150 words. Respond in plain text only.
"""


class RecommendationAgent(BaseAgent):

    @property
    def name(self) -> str:
        return "recommendation"

    def execute(self, task: AgentTask) -> AgentResult:
        try:
            return self._execute(task)
        except Exception as exc:
            return self._build_error_result(task, [str(exc)])

    def _execute(self, task: AgentTask) -> AgentResult:
        user_id = task.user_id
        user_profile = task.session_context.get("user_profile", {})

        # Step 1: load all signals
        recent_searches = search_history_repo.get_recent_searches(
            self._conn, user_id, limit=config.MAX_SEARCH_HISTORY_FOR_RECOMMENDATION
        )
        bookings = bookings_repo.get_user_bookings(self._conn, user_id)
        ltm_entries = memory_repo.read_all_for_user(self._conn, user_id)

        # Step 2: summarise signals for LLM
        signal_context = self._build_signal_context(
            recent_searches, bookings, ltm_entries, user_profile
        )

        # Step 3: derive preference strategy
        strategy = self._derive_strategy(signal_context)

        # Step 4: query available properties
        candidate_properties = self._fetch_candidates(strategy, user_profile)

        if not candidate_properties:
            # Fallback: return top available properties regardless of preference
            candidate_properties = properties_repo.get_available_properties(self._conn)

        # Step 5: score properties
        scored = self._score_properties(candidate_properties, strategy)

        # Step 6: top 5
        top_properties = [Property.from_dict(p) for p, _ in scored[:5]]

        # Step 7: generate reasoning
        signals_used = self._extract_signal_labels(recent_searches, bookings, ltm_entries)
        reasoning = self._generate_reasoning(
            top_properties, signal_context, signals_used
        )

        return AgentResult(
            task_id=task.task_id,
            agent_name=self.name,
            success=True,
            data={
                "recommendations": [p.__dict__ for p in top_properties],
                "reasoning": reasoning,
                "signals_used": signals_used,
                "strategy": strategy,
            },
            natural_response=reasoning,
            memory_updates=[
                {
                    "agent": self.name,
                    "key": "last_recommendation_run",
                    "value": task.task_id,
                    "source": "inferred",
                }
            ],
        )

    def _build_signal_context(
        self,
        searches: list[dict],
        bookings: list[dict],
        ltm: list[dict],
        profile: dict,
    ) -> dict:
        """Compact representation of all available signals."""
        city_counts: Counter = Counter()
        type_counts: Counter = Counter()
        feature_counts: Counter = Counter()
        price_samples: list[int] = []

        for s in searches:
            f = s.get("filters", {})
            if f.get("city"):
                city_counts[f["city"]] += 1
            if f.get("type") and f["type"] != "any":
                type_counts[f["type"]] += 1
            for feat in f.get("features") or []:
                feature_counts[feat] += 1
            if f.get("max_price_pcm"):
                price_samples.append(f["max_price_pcm"])

        confirmed_bookings = [b for b in bookings if b["status"] in ("confirmed", "completed")]

        return {
            "city_frequency": dict(city_counts.most_common(3)),
            "type_frequency": dict(type_counts.most_common(3)),
            "common_features": list(feature_counts.keys())[:5],
            "avg_price_pcm": int(sum(price_samples) / len(price_samples)) if price_samples else None,
            "total_searches": len(searches),
            "confirmed_bookings_count": len(confirmed_bookings),
            "ltm_keys": [f"{e['agent']}.{e['key']}={e['value']}" for e in ltm[:5]],
            "stated_preferences": {
                "cities": profile.get("preferred_cities", []),
                "type": profile.get("preferred_type"),
                "min_bedrooms": profile.get("min_bedrooms"),
                "max_budget_pcm": profile.get("max_budget_pcm"),
            },
        }

    def _derive_strategy(self, signal_context: dict) -> dict:
        messages = [
            {
                "role": "user",
                "content": f"User signal context:\n{json.dumps(signal_context, indent=2)}",
            }
        ]
        try:
            raw = self._llm.complete(STRATEGY_SYSTEM, messages, max_tokens=256)
            return _extract_json(raw)
        except (LLMError, json.JSONDecodeError):
            # Fallback: derive from stated preferences
            prefs = signal_context.get("stated_preferences", {})
            return {
                "preferred_city": prefs.get("cities", [None])[0] if prefs.get("cities") else None,
                "preferred_type": prefs.get("type"),
                "max_price_pcm": prefs.get("max_budget_pcm"),
                "min_bedrooms": prefs.get("min_bedrooms"),
                "must_have_features": [],
                "avoid_features": [],
            }

    def _fetch_candidates(self, strategy: dict, profile: dict) -> list[dict]:
        filters: dict = {"status": "available"}
        city = strategy.get("preferred_city") or (
            profile.get("preferred_cities", [None])[0]
            if profile.get("preferred_cities") else None
        )
        if city:
            filters["city"] = city
        if strategy.get("preferred_type"):
            filters["type"] = strategy["preferred_type"]
        if strategy.get("max_price_pcm"):
            filters["max_price_pcm"] = strategy["max_price_pcm"]
        if strategy.get("min_bedrooms"):
            filters["min_bedrooms"] = strategy["min_bedrooms"]

        results = properties_repo.search_properties(self._conn, filters)
        if not results and city:
            # Relax city and try nationally
            filters.pop("city", None)
            results = properties_repo.search_properties(self._conn, filters)
        return results

    def _score_properties(
        self, properties: list[dict], strategy: dict
    ) -> list[tuple[dict, int]]:
        scored = []
        preferred_city = (strategy.get("preferred_city") or "").lower()
        preferred_type = (strategy.get("preferred_type") or "").lower()
        must_have = [f.lower() for f in strategy.get("must_have_features", [])]
        avoid = [f.lower() for f in strategy.get("avoid_features", [])]

        for prop in properties:
            score = 0
            if preferred_city and prop.get("city", "").lower() == preferred_city:
                score += 3
            if preferred_type and prop.get("type", "").lower() == preferred_type:
                score += 2
            features = [f.lower() for f in prop.get("features", [])]
            for mf in must_have:
                if mf in features:
                    score += 1
            for af in avoid:
                if af in features:
                    score -= 2
            if strategy.get("min_bedrooms") and prop.get("bedrooms", 0) >= strategy["min_bedrooms"]:
                score += 1
            scored.append((prop, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def _extract_signal_labels(
        self, searches: list[dict], bookings: list[dict], ltm: list[dict]
    ) -> list[str]:
        labels = []
        if searches:
            labels.append(f"{len(searches)} recent search(es)")
            cities = [s.get("filters", {}).get("city") for s in searches if s.get("filters", {}).get("city")]
            if cities:
                top = Counter(cities).most_common(1)[0]
                labels.append(f"most searched city: {top[0]} ({top[1]} times)")
        confirmed = [b for b in bookings if b["status"] in ("confirmed", "completed")]
        if confirmed:
            labels.append(f"{len(confirmed)} confirmed booking(s)")
        for e in ltm[:3]:
            labels.append(f"remembered: {e['key']}={e['value']}")
        return labels

    def _generate_reasoning(
        self,
        properties: list[Property],
        signal_context: dict,
        signals_used: list[str],
    ) -> str:
        if not properties:
            return "I couldn't find any matching properties for you right now."

        summaries = "\n".join(
            f"  • {p.title} ({p.city}, {p.price_pcm_display})" for p in properties
        )
        messages = [
            {
                "role": "user",
                "content": (
                    f"Signals used: {', '.join(signals_used) or 'none yet'}\n\n"
                    f"Signal context:\n{json.dumps(signal_context)}\n\n"
                    f"Recommended properties:\n{summaries}"
                ),
            }
        ]
        try:
            return self._llm.complete(REASONING_SYSTEM, messages, max_tokens=200)
        except LLMError:
            return (
                f"Based on your history ({', '.join(signals_used[:2]) or 'your profile'}), "
                f"here are {len(properties)} propert{'y' if len(properties)==1 else 'ies'} "
                f"I think you'd like:\n"
                + "\n".join(f"  • {p.title}" for p in properties)
            )
