"""
In-process session memory.

One InMemoryStore is created per user session (CLI run) and lives only
as long as that process.  It is NOT persisted between runs — that is
the job of LongTermMemory.

The Coordinator:
  - Creates this at session start
  - Writes agent result.memory_updates into it after each agent call
  - Passes a snapshot to the next agent via AgentTask.session_context

Agents:
  - Read from task.session_context (they never hold a reference to the store)
  - Write memory_updates in their AgentResult (Coordinator applies them)
"""
from typing import Any


class InMemoryStore:
    def __init__(self, user_id: str):
        self.user_id = user_id
        self._store: dict[str, Any] = {}

    def set(self, key: str, value: Any) -> None:
        self._store[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self._store.get(key, default)

    def get_all(self) -> dict:
        return dict(self._store)

    def delete(self, key: str) -> None:
        self._store.pop(key, None)

    def clear(self) -> None:
        self._store.clear()

    def __contains__(self, key: str) -> bool:
        return key in self._store
