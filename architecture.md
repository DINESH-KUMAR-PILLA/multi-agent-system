# Property Intelligence Platform — Architecture Document

## Overview

A multi-agent system for UK real estate.  Users converse naturally; the Coordinator
routes each message to the right specialist agent(s), threads results between them,
and returns a single coherent response.

---

## Agent Architecture

```
User Input
    │
    ▼
┌─────────────────────────────────────────────────┐
│                  COORDINATOR                     │
│  1. Classify intent (LLM → JSON)                │
│  2. Resolve agent sequence (dict lookup)         │
│  3. Build context per agent                      │
│  4. Execute agents sequentially                  │
│  5. Persist memory updates                       │
│  6. Fire notifications if needed                 │
│  7. Synthesise response                          │
└──────────────────┬──────────────────────────────┘
                   │
       ┌───────────┴───────────┐
       ▼                       ▼
┌──────────────┐   ┌──────────────────────┐
│   Property   │   │     BookingAgent     │
│ SearchAgent  │   │  (book / cancel /    │
│              │   │   reschedule / list) │
└──────────────┘   └──────────────────────┘
                   ┌──────────────────────┐
                   │  Recommendation      │
                   │     Agent            │
                   │  (reads DB directly) │
                   └──────────────────────┘
```

**Invariants:**
- Every message enters via the Coordinator — nothing else
- Agents never call each other
- NotificationService is called only by the Coordinator, never by agents
- LLM calls return JSON for structured outputs (makes tests deterministic)

---

## Data Flow: Multi-Step Request

Example: "Find me a 2-bed flat in Manchester and book the first one for Saturday"

```
1. Coordinator → IntentClassifier
   └─ Returns: {primary_intent: "compound_search_and_book",
                extracted_entities: {city: "Manchester", bedrooms: 2, date: "2026-04-12"}}

2. AgentRegistry.resolve() → ["property_search", "booking"]

3. Execute PropertySearchAgent(task)
   ├─ LLM: extract filters from message
   ├─ SQL: SELECT * FROM properties WHERE city='Manchester' AND bedrooms>=2
   ├─ Write: search_history row inserted
   └─ Returns: AgentResult{data.session_updates.last_search_results: ["prop_006", "prop_007"]}

4. Coordinator writes session_store["last_search_results"] = ["prop_006", "prop_007"]

5. Execute BookingAgent(task) ← session_context now has last_search_results
   ├─ Resolves property_id = session_context["last_search_results"][0] = "prop_006"
   ├─ Checks conflict: no conflict
   ├─ INSERT INTO bookings...
   └─ Returns: AgentResult{metadata.send_notification: True}

6. Coordinator persists memory_updates to long_term_memory

7. Coordinator calls NotificationService.send_booking_confirmation()

8. Coordinator synthesises both responses → single reply to user
```

---

## Memory Architecture

```
                    ┌─────────────────────────────┐
                    │         MEMORY               │
                    │                              │
Short-term:         │   InMemoryStore              │
(per session,       │   dict: key → value          │
 in-process)        │   e.g. last_search_results   │
                    │                              │
Long-term:          │   LongTermMemory             │
(persisted,         │   SQLite: long_term_memory   │
 across sessions)   │   (user_id, agent, key, val) │
                    │                              │
Cross-agent:        │   Recommendation Agent reads  │
(DB reads, not      │   search_history + bookings  │
 messaging)         │   directly from SQLite       │
                    └─────────────────────────────┘
```

### Why cross-agent memory is DB reads, not messages

If the Recommendation Agent called the Search Agent to get history, a booking
test would need to wire up both agents.  Instead, all three agents write their
events into the database, and the Recommendation Agent reads them as needed.
This is a data access problem, not a coordination problem.

---

## Data Schema

| Table | Owner | Purpose |
|---|---|---|
| `properties` | System | Property catalogue (20+ UK records seeded) |
| `bookings` | BookingAgent (write) / all (read) | Viewing appointments |
| `user_profiles` | System | Stated preferences + contact info |
| `search_history` | PropertySearchAgent (write) | Every search with filters and results |
| `long_term_memory` | Coordinator (write) | Inferred + explicit facts per user/agent |
| `notifications_log` | NotificationService | Delivery record |

Prices are stored as **integer pence** (£1,500/month = `150000`).
This avoids float comparison bugs in SQL `WHERE price <= 150000`.

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| **Coordinator as sole orchestrator** | All routing logic in one file = full traceability |
| **Agents never call each other** | True unit isolation: test each agent with mock LLM + in-memory SQLite |
| **LLM returns JSON for structured outputs** | Parse errors are deterministic; tests just supply valid JSON |
| **Cross-agent memory via DB, not messages** | No hidden coupling between agents |
| **Prices as integer pence** | Eliminates float comparison bugs in SQL |
| **MockLLMClient pops from a list** | Each LLM call gets its own canned response — fully deterministic tests |
| **NotificationService called by Coordinator only** | Agents set a flag; Coordinator acts — concern in exactly one place |
| **No async** | sqlite3 is synchronous; asyncio adds complexity for zero benefit at this scale |
| **No heavy frameworks** | anthropic + stdlib only — nothing to configure, nothing to upgrade |

---

## Component Responsibilities

```
config.py              Constants only. No logic.

db/schema.py           CREATE TABLE statements + run_migrations()
db/connection.py       get_connection() factory
db/*_repo.py           CRUD per table. All queries parameterised.
db/seed_data.py        20 UK property records. Only inserts once.

models/domain.py       Property, Booking, UserProfile — plain dataclasses
models/agent_task.py   AgentTask — input contract for all agents
models/agent_result.py AgentResult — output contract for all agents

llm/client.py          LLMClient (real) + MockLLMClient (tests)

memory/short_term.py   InMemoryStore — in-process dict, one per session
memory/long_term.py    LongTermMemory — wraps memory_repo, one per session

notifications/notifier.py  NotificationService — prints + logs + persists

agents/base.py                 BaseAgent ABC
agents/property_search_agent.py  Search, filter, write history
agents/booking_agent.py          Book / cancel / reschedule / list
agents/recommendation_agent.py   Analyse history, score, explain

coordinator/intent_classifier.py  LLM → IntentResult (JSON-only)
coordinator/agent_registry.py     Intent → [agent_names] dict lookup
coordinator/context_builder.py    Assemble session_context per agent
coordinator/coordinator.py        8-step handle() orchestration

main.py     CLI REPL. Wires everything. Never raises.
```

---

## Authentication & Multi-User Isolation

- `user_id` is supplied at CLI startup: `python main.py --user-id alice`
- Every DB query is parameterised and filtered by `user_id`
- Each process has its own `InMemoryStore` — no shared in-process state
- `long_term_memory` rows include `user_id` as a non-nullable column
- Two concurrent `python main.py` processes with different `--user-id` values
  are fully isolated (SQLite WAL mode handles concurrent reads)

---

## Testing Strategy

```
tests/unit/           One file per component. Real in-memory SQLite. Mock LLM.
tests/integration/    Full Coordinator + all agents wired. Mock LLM.
tests/e2e/            3-turn conversation. All LLM calls mocked. No API key needed.
```

Run all tests:
```bash
pytest tests/ -v
```

No `ANTHROPIC_API_KEY` is required for tests — all LLM calls are intercepted
by `MockLLMClient`.

---

## Extending the System

**Adding a new agent:**
1. Create `agents/my_agent.py` extending `BaseAgent`
2. Register it in `coordinator/agent_registry.py` INTENT_TO_AGENTS
3. Add a unit test in `tests/unit/`

**Adding a new intent:**
1. Add the label to `INTENT_TO_AGENTS` in `agent_registry.py`
2. Add it to `CLASSIFIER_SYSTEM` in `intent_classifier.py`
3. No other changes required

**Switching from console to email notifications:**
Only `notifications/notifier.py` needs to change.
All agents and the Coordinator remain unchanged.
