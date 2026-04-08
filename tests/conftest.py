"""
Shared pytest fixtures.

Fixture design principles:
  - db_conn: always in-memory SQLite — fast, isolated, and never touches disk
  - mock_llm: MockLLMClient that callers pre-load with canned responses
  - test_user: a real DB row so FK constraints pass
  - All fixtures are function-scoped by default (fresh state per test)
"""
import json
import sqlite3

import pytest

from db.schema import run_migrations
from db.users_repo import create_user
from db.properties_repo import insert_property
from llm.client import MockLLMClient


TEST_USER_ID = "test_user_001"
TEST_USER_2_ID = "test_user_002"

SAMPLE_PROPERTIES = [
    {
        "id": "prop_test_001",
        "title": "2-bed flat in Camden",
        "address": "1 Test Road, Camden",
        "city": "London",
        "postcode": "NW1 1AA",
        "type": "flat",
        "bedrooms": 2,
        "bathrooms": 1,
        "price_pcm": 200000,
        "price_sale": 50000000,
        "is_for_sale": True,
        "is_for_rent": True,
        "description": "Test property",
        "features": ["garden", "parking"],
        "status": "available",
    },
    {
        "id": "prop_test_002",
        "title": "3-bed house in Manchester",
        "address": "5 Test Street, Manchester",
        "city": "Manchester",
        "postcode": "M1 1AA",
        "type": "house",
        "bedrooms": 3,
        "bathrooms": 2,
        "price_pcm": 150000,
        "price_sale": 35000000,
        "is_for_sale": True,
        "is_for_rent": True,
        "description": "Test house",
        "features": ["garden", "garage"],
        "status": "available",
    },
    {
        "id": "prop_test_003",
        "title": "1-bed flat in Birmingham",
        "address": "10 Test Ave, Birmingham",
        "city": "Birmingham",
        "postcode": "B1 1AA",
        "type": "flat",
        "bedrooms": 1,
        "bathrooms": 1,
        "price_pcm": 90000,
        "is_for_rent": True,
        "description": "Small flat",
        "features": ["pet-friendly"],
        "status": "available",
    },
    {
        "id": "prop_test_004",
        "title": "2-bed flat in Northern Quarter",
        "address": "5 Test Lane, Manchester",
        "city": "Manchester",
        "postcode": "M4 1AA",
        "type": "flat",
        "bedrooms": 2,
        "bathrooms": 1,
        "price_pcm": 130000,
        "price_sale": 28000000,
        "is_for_sale": True,
        "is_for_rent": True,
        "description": "City centre Manchester flat",
        "features": ["parking", "gym"],
        "status": "available",
    },
]


@pytest.fixture
def db_conn():
    """Fresh in-memory SQLite connection with schema applied and seed data loaded."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    run_migrations(conn)

    # Insert test users
    create_user(conn, {
        "user_id": TEST_USER_ID,
        "name": "Test User",
        "email": "test@example.com",
        "preferred_cities": ["London"],
        "preferred_type": "flat",
        "min_bedrooms": 2,
        "max_budget_pcm": 250000,
    })
    create_user(conn, {
        "user_id": TEST_USER_2_ID,
        "name": "Test User 2",
        "email": "test2@example.com",
    })

    # Insert sample properties
    for prop in SAMPLE_PROPERTIES:
        insert_property(conn, prop)

    yield conn
    conn.close()


@pytest.fixture
def mock_llm():
    """Returns a fresh MockLLMClient.  Tests call mock_llm.push() to add responses."""
    return MockLLMClient()


@pytest.fixture
def test_user_id():
    return TEST_USER_ID


@pytest.fixture
def test_user_2_id():
    return TEST_USER_2_ID


# ── JSON helpers for building canned LLM responses ──────────────────

def make_intent_response(
    primary_intent: str,
    entities: dict | None = None,
    requires_multiple: bool = False,
    confidence: float = 0.95,
) -> str:
    return json.dumps({
        "primary_intent": primary_intent,
        "secondary_intents": [],
        "confidence": confidence,
        "extracted_entities": entities or {},
        "requires_multiple_agents": requires_multiple,
        "reasoning": f"Test classification: {primary_intent}",
    })


def make_filter_response(
    city: str | None = None,
    type_: str | None = None,
    min_bedrooms: int | None = None,
    max_price_pcm: int | None = None,
) -> str:
    return json.dumps({
        "city": city,
        "postcode": None,
        "type": type_,
        "min_bedrooms": min_bedrooms,
        "max_price_pcm": max_price_pcm,
        "max_price_sale": None,
        "features": None,
        "is_for_sale": None,
        "is_for_rent": True,
    })


def make_strategy_response(
    city: str | None = None,
    type_: str | None = None,
    max_price_pcm: int | None = None,
) -> str:
    return json.dumps({
        "preferred_city": city,
        "preferred_type": type_,
        "max_price_pcm": max_price_pcm,
        "max_price_sale": None,
        "must_have_features": [],
        "avoid_features": [],
        "min_bedrooms": None,
    })
