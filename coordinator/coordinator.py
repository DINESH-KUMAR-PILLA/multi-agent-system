"""
Coordinator

The single orchestration point.  Every user message passes through here.
Nothing else in the system knows about the full agent pipeline.

Eight-step handle() flow:
  1. Classify intent (IntentClassifier → IntentResult)
  2. Resolve agent sequence (AgentRegistry.resolve → [agent_names])
  3. Build context (ContextBuilder.build → dict)
  4. Execute agents sequentially, updating short-term store between calls
  5. Persist memory updates (LongTermMemory.apply_updates)
  6. Fire notifications (NotificationService, if agent flagged it)
  7. Synthesise response (single agent: return as-is; multi-agent: LLM synthesis)
  8. Append to conversation history and return

Design rules enforced here:
  - Agents never call each other — Coordinator threads the results
  - NotificationService is only called here, not in agents
  - All errors are caught and turned into user-facing messages (REPL never dies)
"""
import json
import sqlite3
from dataclasses import dataclass, field
from uuid import uuid4

from coordinator.intent_classifier import IntentClassifier, IntentResult
from coordinator.agent_registry import AgentRegistry
from coordinator.context_builder import ContextBuilder
from db import users_repo
from llm.client import LLMClientProtocol, LLMError
from memory.short_term import InMemoryStore
from memory.long_term import LongTermMemory
from models.agent_task import AgentTask
from models.agent_result import AgentResult
from notifications.notifier import NotificationService, BookingNotification


@dataclass
class CoordinatorResponse:
    """
    Rich response returned by handle_rich().
    The CLI uses .text only; the UI uses .agent_results for rich rendering.
    """
    text: str
    intent: str = "unknown"
    agent_results: list = field(default_factory=list)  # list[AgentResult]


SYNTHESIS_SYSTEM = """\
You are a UK property assistant synthesising results from multiple specialised agents
into a single, coherent, helpful response for the user.

Combine the information naturally — do not mention "agents" or internal system details.
Keep the response clear, friendly, and concise (under 400 words).
Respond in plain text only.
"""

WELCOME_SYSTEM = """\
You are a UK property assistant.  A returning user has just started a session.
Write a warm, brief (1-2 sentence) welcome message.
If they have a preferred city or property type, mention it.
If they have a name, use it.
Respond in plain text only.
"""


class Coordinator:
    def __init__(
        self,
        llm: LLMClientProtocol,
        registry: AgentRegistry,
        conn: sqlite3.Connection,
        notifier: NotificationService | None = None,
    ):
        self._llm = llm
        self._registry = registry
        self._conn = conn
        self._notifier = notifier or NotificationService(conn)
        self._classifier = IntentClassifier(llm)
        self._context_builder = ContextBuilder(conn)

    def handle(
        self,
        user_message: str,
        user_id: str,
        session_store: InMemoryStore,
        long_term_memory: LongTermMemory,
        conversation_history: list[dict],
    ) -> str:
        """
        Process one user turn.  Returns the assistant's response string.
        Never raises — all failures produce a user-friendly fallback message.
        """
        # ── Step 1: classify intent ───────────────────────────────────
        intent_result = self._classifier.classify(user_message, conversation_history)

        # ── Step 2: resolve agent sequence ────────────────────────────
        agent_names = self._registry.resolve(intent_result)

        if not agent_names:
            response = self._handle_unknown(user_message, conversation_history)
            self._append_history(conversation_history, user_message, response)
            return response

        # ── Steps 3–4: execute agents sequentially ────────────────────
        completed_results: list[AgentResult] = []

        for agent_name in agent_names:
            context = self._context_builder.build(
                user_id=user_id,
                intent_result=intent_result,
                session_store=session_store,
                long_term_memory=long_term_memory,
                prior_agent_results=completed_results,
            )

            task = AgentTask(
                task_id=str(uuid4()),
                agent_name=agent_name,
                user_id=user_id,
                intent=intent_result.primary_intent,
                raw_message=user_message,
                parameters=intent_result.extracted_entities or {},
                session_context=context,
                conversation_history=list(conversation_history),
            )

            agent = self._registry.get(agent_name)
            result = agent.execute(task)
            completed_results.append(result)

            # Apply short-term session updates immediately so the NEXT
            # agent in this turn can read them via session_context
            self._apply_session_updates(result, session_store)

        # ── Step 5: persist long-term memory ─────────────────────────
        for result in completed_results:
            long_term_memory.apply_updates(result.memory_updates)

        # ── Step 6: fire notifications ────────────────────────────────
        for result in completed_results:
            self._maybe_notify(result, user_id)

        # ── Step 7: synthesise response ───────────────────────────────
        response = self._synthesise(user_message, completed_results, conversation_history)

        # ── Step 8: append to history and return ──────────────────────
        self._append_history(conversation_history, user_message, response)
        return response

    def handle_rich(
        self,
        user_message: str,
        user_id: str,
        session_store: InMemoryStore,
        long_term_memory: LongTermMemory,
        conversation_history: list[dict],
    ) -> "CoordinatorResponse":
        """
        Same as handle() but returns a CoordinatorResponse that includes
        the structured AgentResult list alongside the text.
        Used by the Streamlit UI to render rich property cards.
        """
        intent_result = self._classifier.classify(user_message, conversation_history)
        agent_names = self._registry.resolve(intent_result)

        if not agent_names:
            text = self._handle_unknown(user_message, conversation_history)
            self._append_history(conversation_history, user_message, text)
            return CoordinatorResponse(text=text, intent=intent_result.primary_intent)

        completed_results: list[AgentResult] = []
        for agent_name in agent_names:
            context = self._context_builder.build(
                user_id=user_id,
                intent_result=intent_result,
                session_store=session_store,
                long_term_memory=long_term_memory,
                prior_agent_results=completed_results,
            )
            task = AgentTask(
                task_id=str(uuid4()),
                agent_name=agent_name,
                user_id=user_id,
                intent=intent_result.primary_intent,
                raw_message=user_message,
                parameters=intent_result.extracted_entities or {},
                session_context=context,
                conversation_history=list(conversation_history),
            )
            result = self._registry.get(agent_name).execute(task)
            completed_results.append(result)
            self._apply_session_updates(result, session_store)

        for result in completed_results:
            long_term_memory.apply_updates(result.memory_updates)
        for result in completed_results:
            self._maybe_notify(result, user_id)

        text = self._synthesise(user_message, completed_results, conversation_history)
        self._append_history(conversation_history, user_message, text)
        return CoordinatorResponse(
            text=text,
            intent=intent_result.primary_intent,
            agent_results=completed_results,
        )

    def build_welcome_message(self, user_id: str) -> str:
        """Personalised welcome for returning users."""
        user = users_repo.get_user(self._conn, user_id) or {}
        profile_summary = {
            "name": user.get("name", ""),
            "preferred_cities": user.get("preferred_cities", []),
            "preferred_type": user.get("preferred_type"),
        }
        messages = [
            {
                "role": "user",
                "content": f"User profile: {json.dumps(profile_summary)}",
            }
        ]
        try:
            return self._llm.complete(WELCOME_SYSTEM, messages, max_tokens=80)
        except LLMError as e:
            # Surface auth/model errors immediately so the user knows to fix their key
            err = str(e)
            if "401" in err or "authentication" in err.lower() or "invalid" in err.lower():
                raise
            name = user.get("name", "")
            greeting = f"Welcome back{', ' + name if name else ''}!"
            if user.get("preferred_cities"):
                greeting += f" Last time you were looking in {user['preferred_cities'][0]}."
            return greeting

    # ── Private helpers ───────────────────────────────────────────────

    def _apply_session_updates(
        self, result: AgentResult, session_store: InMemoryStore
    ) -> None:
        """
        Write short-term session keys from the agent's result.
        session_updates live in result.data["session_updates"] by convention.
        """
        session_updates = result.data.get("session_updates", {})
        for key, value in session_updates.items():
            session_store.set(key, value)

    def _maybe_notify(self, result: AgentResult, user_id: str) -> None:
        if not result.metadata.get("send_notification"):
            return
        if not self._notifier:
            return

        notif_data = result.metadata.get("notification_data", {})
        user = users_repo.get_user(self._conn, user_id) or {}

        notification = BookingNotification(
            user_id=user_id,
            user_name=user.get("name", user_id),
            user_email=user.get("email", f"{user_id}@example.com"),
            property_title=notif_data.get("property_title", ""),
            property_address=notif_data.get("property_address", ""),
            viewing_date=notif_data.get("viewing_date", ""),
            viewing_time=notif_data.get("viewing_time", ""),
            booking_id=notif_data.get("booking_id", ""),
        )

        notif_type = notif_data.get("type", "confirmation")
        if notif_type == "cancellation":
            self._notifier.send_cancellation_notice(notification)
        elif notif_type == "reschedule":
            self._notifier.send_reschedule_notice(notification)
        else:
            self._notifier.send_booking_confirmation(notification)

    def _synthesise(
        self,
        user_message: str,
        results: list[AgentResult],
        conversation_history: list[dict],
    ) -> str:
        # If only one agent ran, return its response directly
        if len(results) == 1:
            result = results[0]
            if result.success:
                return result.natural_response
            # Failed: return the agent's error response
            return result.natural_response

        # Multiple agents: build a combined summary and ask LLM to unify it
        success_results = [r for r in results if r.success]
        failed_results = [r for r in results if not r.success]

        if not success_results:
            # All failed
            errors = "; ".join(e for r in failed_results for e in r.errors)
            return f"I'm sorry, I wasn't able to complete that request. {errors}"

        agent_summaries = "\n\n".join(
            f"--- {r.agent_name.upper().replace('_', ' ')} ---\n{r.natural_response}"
            for r in success_results
        )

        if failed_results:
            agent_summaries += "\n\n--- PARTIAL FAILURE ---\n" + "\n".join(
                r.natural_response for r in failed_results
            )

        messages = [
            {"role": "user", "content": f"Original user request: {user_message}"},
            {
                "role": "user",
                "content": f"Agent results to synthesise:\n\n{agent_summaries}",
            },
        ]
        try:
            return self._llm.complete(
                SYNTHESIS_SYSTEM, messages, max_tokens=500
            )
        except LLMError:
            # Fallback: concatenate responses with a separator
            return "\n\n".join(r.natural_response for r in success_results)

    def _handle_unknown(
        self, user_message: str, conversation_history: list[dict]
    ) -> str:
        fallback_system = """\
You are a helpful UK property assistant.  You couldn't understand the user's request.
Politely acknowledge you didn't understand and guide them toward what you can help with:
  • Finding properties (search by location, budget, bedrooms)
  • Booking property viewings
  • Cancelling or rescheduling viewings
  • Getting personalised property recommendations
Keep it brief and friendly. Respond in plain text only.
"""
        messages = [{"role": "user", "content": user_message}]
        # NOTE: Do NOT catch LLMError here — let it propagate so the UI can
        # show the real error (e.g. invalid API key) instead of a silent fallback.
        return self._llm.complete(fallback_system, messages, max_tokens=150)

    @staticmethod
    def _append_history(
        history: list[dict], user_message: str, assistant_response: str
    ) -> None:
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": assistant_response})
