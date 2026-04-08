"""
Unit tests for IntentClassifier.

The classifier returns structured JSON.  Tests supply canned JSON responses
via MockLLMClient and assert the parsed IntentResult.

Key invariant: any parse failure must produce intent="unknown", never raise.
"""
import json

import pytest

from coordinator.intent_classifier import IntentClassifier, IntentResult
from tests.conftest import make_intent_response


class TestIntentClassifier:

    def test_classifies_search_intent(self, mock_llm):
        mock_llm.push(make_intent_response(
            "search_properties",
            entities={"city": "London", "bedrooms": 2},
        ))
        classifier = IntentClassifier(mock_llm)
        result = classifier.classify("Find me a 2-bed flat in London", [])

        assert result.primary_intent == "search_properties"
        assert result.extracted_entities["city"] == "London"
        assert result.extracted_entities["bedrooms"] == 2
        assert result.confidence > 0

    def test_classifies_book_viewing_intent(self, mock_llm):
        mock_llm.push(make_intent_response(
            "book_viewing",
            entities={"date": "2026-05-10", "time": "14:00"},
        ))
        classifier = IntentClassifier(mock_llm)
        result = classifier.classify("Book a viewing for Saturday at 2pm", [])

        assert result.primary_intent == "book_viewing"

    def test_classifies_compound_intent(self, mock_llm):
        mock_llm.push(make_intent_response(
            "compound_search_and_book",
            requires_multiple=True,
        ))
        classifier = IntentClassifier(mock_llm)
        result = classifier.classify(
            "Find me a flat in Manchester and book a viewing for the best one", []
        )

        assert result.primary_intent == "compound_search_and_book"
        assert result.requires_multiple_agents is True

    def test_classifies_recommendations_intent(self, mock_llm):
        mock_llm.push(make_intent_response("get_recommendations"))
        classifier = IntentClassifier(mock_llm)
        result = classifier.classify("What would you recommend for me?", [])

        assert result.primary_intent == "get_recommendations"

    def test_malformed_llm_response_falls_back_to_unknown(self, mock_llm):
        """Garbage JSON → intent=unknown, no exception."""
        mock_llm.push("this is not json at all !!!")
        classifier = IntentClassifier(mock_llm)
        result = classifier.classify("something", [])

        assert result.primary_intent == "unknown"

    def test_partial_json_falls_back_to_unknown(self, mock_llm):
        """JSON missing required fields → intent=unknown."""
        mock_llm.push(json.dumps({"intent": "something_random"}))
        classifier = IntentClassifier(mock_llm)
        result = classifier.classify("blah", [])

        assert result.primary_intent == "unknown"

    def test_cancel_intent_classified(self, mock_llm):
        mock_llm.push(make_intent_response(
            "cancel_viewing",
            entities={"booking_id": "booking_abc"},
        ))
        classifier = IntentClassifier(mock_llm)
        result = classifier.classify("Cancel my viewing booking", [])

        assert result.primary_intent == "cancel_viewing"

    def test_conversation_history_included_in_llm_call(self, mock_llm):
        """Classifier should include conversation history in the messages."""
        mock_llm.push(make_intent_response("search_properties"))
        classifier = IntentClassifier(mock_llm)

        history = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        classifier.classify("Find a flat", history)

        call = mock_llm.calls[0]
        # The last message should be the current query
        assert call["messages"][-1]["content"] == "Find a flat"
        # Prior history should be included
        assert len(call["messages"]) > 1

    def test_intent_result_unknown_factory(self):
        """IntentResult.unknown() returns sensible defaults."""
        result = IntentResult.unknown("test reason")
        assert result.primary_intent == "unknown"
        assert result.reasoning == "test reason"
        assert result.requires_multiple_agents is False
