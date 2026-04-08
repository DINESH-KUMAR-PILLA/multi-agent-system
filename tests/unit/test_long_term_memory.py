"""
Unit tests for LongTermMemory.

Uses the in-memory SQLite fixture from conftest.
Validates persistence semantics and multi-user isolation.
"""
import pytest

from memory.long_term import LongTermMemory
from tests.conftest import TEST_USER_ID, TEST_USER_2_ID


class TestLongTermMemory:

    def test_write_and_read_roundtrip(self, db_conn):
        ltm = LongTermMemory(db_conn, TEST_USER_ID)
        ltm.write("search", "preferred_city", "London", "inferred")
        value = ltm.read("search", "preferred_city")
        assert value == "London"

    def test_read_missing_key_returns_none(self, db_conn):
        ltm = LongTermMemory(db_conn, TEST_USER_ID)
        assert ltm.read("search", "nonexistent_key") is None

    def test_write_overwrites_existing_key(self, db_conn):
        """Upsert semantics: second write wins."""
        ltm = LongTermMemory(db_conn, TEST_USER_ID)
        ltm.write("search", "preferred_city", "London", "inferred")
        ltm.write("search", "preferred_city", "Manchester", "inferred")
        assert ltm.read("search", "preferred_city") == "Manchester"

    def test_read_all_returns_all_entries_for_user(self, db_conn):
        ltm = LongTermMemory(db_conn, TEST_USER_ID)
        ltm.write("search", "city", "London", "inferred")
        ltm.write("booking", "last_property", "prop_001", "explicit")
        entries = ltm.read_all()
        assert len(entries) == 2
        keys = {e["key"] for e in entries}
        assert "city" in keys
        assert "last_property" in keys

    def test_read_all_filters_by_user(self, db_conn):
        """User A's memory must not appear in User B's read_all."""
        ltm_a = LongTermMemory(db_conn, TEST_USER_ID)
        ltm_b = LongTermMemory(db_conn, TEST_USER_2_ID)

        ltm_a.write("search", "city", "London", "inferred")
        ltm_b.write("search", "city", "Manchester", "inferred")

        entries_a = ltm_a.read_all()
        entries_b = ltm_b.read_all()

        assert all(e["user_id"] == TEST_USER_ID for e in entries_a)
        assert all(e["user_id"] == TEST_USER_2_ID for e in entries_b)
        assert len(entries_a) == 1
        assert len(entries_b) == 1

    def test_read_by_agent_filters_correctly(self, db_conn):
        ltm = LongTermMemory(db_conn, TEST_USER_ID)
        ltm.write("search", "preferred_city", "London", "inferred")
        ltm.write("booking", "last_booked", "prop_001", "explicit")

        search_entries = ltm.read_by_agent("search")
        booking_entries = ltm.read_by_agent("booking")

        assert all(e["agent"] == "search" for e in search_entries)
        assert all(e["agent"] == "booking" for e in booking_entries)

    def test_apply_updates_persists_list(self, db_conn):
        """apply_updates() processes a list of update dicts."""
        ltm = LongTermMemory(db_conn, TEST_USER_ID)
        updates = [
            {"agent": "search", "key": "city", "value": "Bristol", "source": "inferred"},
            {"agent": "search", "key": "type", "value": "flat", "source": "inferred"},
        ]
        ltm.apply_updates(updates)

        assert ltm.read("search", "city") == "Bristol"
        assert ltm.read("search", "type") == "flat"

    def test_apply_updates_uses_coordinator_as_default_agent(self, db_conn):
        ltm = LongTermMemory(db_conn, TEST_USER_ID)
        updates = [
            {"key": "some_key", "value": "some_value", "source": "explicit"},
            # Note: no "agent" field
        ]
        ltm.apply_updates(updates)

        value = ltm.read("coordinator", "some_key")
        assert value == "some_value"
