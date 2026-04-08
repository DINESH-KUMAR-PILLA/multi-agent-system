"""
Unit tests for InMemoryStore (short-term memory).

These are pure unit tests with no DB or LLM dependency.
"""
import pytest

from memory.short_term import InMemoryStore


class TestInMemoryStore:

    def test_set_and_get_roundtrip(self):
        store = InMemoryStore("user_001")
        store.set("key", "value")
        assert store.get("key") == "value"

    def test_get_missing_key_returns_default(self):
        store = InMemoryStore("user_001")
        assert store.get("nonexistent") is None
        assert store.get("nonexistent", default="fallback") == "fallback"

    def test_set_overwrites_existing(self):
        store = InMemoryStore("user_001")
        store.set("key", "first")
        store.set("key", "second")
        assert store.get("key") == "second"

    def test_get_all_returns_full_snapshot(self):
        store = InMemoryStore("user_001")
        store.set("a", 1)
        store.set("b", 2)
        snapshot = store.get_all()
        assert snapshot == {"a": 1, "b": 2}

    def test_get_all_returns_copy(self):
        """Mutating the snapshot must not affect the store."""
        store = InMemoryStore("user_001")
        store.set("x", 10)
        snapshot = store.get_all()
        snapshot["x"] = 999
        assert store.get("x") == 10

    def test_clear_empties_store(self):
        store = InMemoryStore("user_001")
        store.set("k", "v")
        store.clear()
        assert store.get_all() == {}

    def test_delete_removes_key(self):
        store = InMemoryStore("user_001")
        store.set("to_delete", "val")
        store.delete("to_delete")
        assert "to_delete" not in store
        assert store.get("to_delete") is None

    def test_contains_operator(self):
        store = InMemoryStore("user_001")
        store.set("present", True)
        assert "present" in store
        assert "absent" not in store

    def test_stores_complex_values(self):
        store = InMemoryStore("user_001")
        store.set("list_key", ["a", "b", "c"])
        store.set("dict_key", {"nested": True})
        assert store.get("list_key") == ["a", "b", "c"]
        assert store.get("dict_key") == {"nested": True}

    def test_user_ids_are_isolated(self):
        """Each InMemoryStore is independent — no shared state."""
        store_a = InMemoryStore("alice")
        store_b = InMemoryStore("bob")
        store_a.set("key", "alice_value")
        assert store_b.get("key") is None
