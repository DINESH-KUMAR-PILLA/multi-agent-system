"""
Persistent memory backed by SQLite.

LongTermMemory wraps memory_repo and is the ONLY way agents and the
Coordinator interact with the long_term_memory table.

Write semantics: upsert on (user_id, agent, key).
Read semantics: returns None when no record exists (not an error).

The Coordinator calls write() after each agent turn, passing the
memory_updates from AgentResult.  Agents never call this directly.
"""
import sqlite3
from typing import Optional

from db import memory_repo


class LongTermMemory:
    def __init__(self, conn: sqlite3.Connection, user_id: str):
        self._conn = conn
        self.user_id = user_id

    def write(self, agent: str, key: str, value: str, source: str = "inferred") -> None:
        memory_repo.write_memory(self._conn, self.user_id, agent, key, value, source)

    def read(self, agent: str, key: str) -> Optional[str]:
        return memory_repo.read_memory(self._conn, self.user_id, agent, key)

    def read_all(self) -> list[dict]:
        return memory_repo.read_all_for_user(self._conn, self.user_id)

    def read_by_agent(self, agent: str) -> list[dict]:
        return memory_repo.read_by_agent(self._conn, self.user_id, agent)

    def apply_updates(self, updates: list[dict]) -> None:
        """
        Convenience method called by the Coordinator.
        Each update dict must have: key, value, source, agent.
        """
        for update in updates:
            self.write(
                agent=update.get("agent", "coordinator"),
                key=update["key"],
                value=str(update["value"]),
                source=update.get("source", "inferred"),
            )
