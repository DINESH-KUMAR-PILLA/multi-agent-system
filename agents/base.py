"""
Base class for all agents.

Every agent must implement execute() and nothing else is required.
The constructor signature is standardised so the AgentRegistry can
wire everything up uniformly.

Agents must:
  - Never call other agents
  - Never call NotificationService
  - Never raise exceptions from execute() (catch and return error result)
  - Return memory_updates for the Coordinator to persist

The _build_error_result() helper ensures consistent error shapes
regardless of which agent produces the failure.
"""
import sqlite3
import time
from abc import ABC, abstractmethod

from llm.client import LLMClientProtocol
from models.agent_task import AgentTask
from models.agent_result import AgentResult


class BaseAgent(ABC):
    def __init__(self, llm: LLMClientProtocol, conn: sqlite3.Connection):
        self._llm = llm
        self._conn = conn

    @abstractmethod
    def execute(self, task: AgentTask) -> AgentResult:
        """Process a task and return a result.  Must never raise."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """The agent's canonical name, matching AgentRegistry keys."""
        ...

    def _timed_execute(self, task: AgentTask) -> AgentResult:
        """Wrap execute() with timing, for use in subclasses that want it."""
        start = time.monotonic()
        result = self.execute(task)
        result.metadata["timing_ms"] = int((time.monotonic() - start) * 1000)
        return result

    def _build_error_result(self, task: AgentTask, errors: list[str]) -> AgentResult:
        return AgentResult(
            task_id=task.task_id,
            agent_name=self.name,
            success=False,
            natural_response=(
                "I'm sorry, I wasn't able to complete that request. "
                + " ".join(errors)
            ),
            errors=errors,
        )
