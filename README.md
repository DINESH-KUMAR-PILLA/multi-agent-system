# Property Intelligence Platform

A multi-agent system for the UK real estate market, built as a technical assessment
for QuantumGandhiva AI.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your API key
export ANTHROPIC_API_KEY=your_key_here

# 3. Run (creates the SQLite DB and seeds it on first launch)
python main.py --user-id user_001
```

## Running Tests (no API key required)

```bash
pytest tests/ -v                    # all tests
pytest tests/unit/ -v               # unit tests only
pytest tests/integration/ -v        # integration tests only
pytest tests/e2e/ -v                # end-to-end scenario
```

## Multiple Users

```bash
# Two isolated sessions:
python main.py --user-id alice --name "Alice"
python main.py --user-id bob   --name "Bob"
```

## Example Conversations

**Flow 1 — Property Search**
```
You: Find me a 2-bed flat in Manchester under £1,500/month
You: What about something with a garden?
You: Book the first one on Friday at 2pm
```

**Flow 2 — Cross-Agent Reasoning**
```
You: Find something similar to what I viewed last time and book it for Saturday
```

**Flow 3 — Booking Management**
```
You: Show me all my bookings
You: Reschedule my Camden viewing to next week Thursday at 10am
```

**Flow 4 — Recommendations**
```
You: Anything new since my last search?
```

Type `exit`, `quit`, or `bye` to end the session.

## Project Structure

```
main.py                  CLI entry point
config.py                Constants
requirements.txt

db/                      Data layer (SQLite)
  schema.py              CREATE TABLE statements
  connection.py          get_connection() factory
  *_repo.py              Parameterised CRUD per table
  seed_data.py           20 UK property records

models/                  Data contracts
  agent_task.py          Input to every agent
  agent_result.py        Output from every agent
  domain.py              Property, Booking, UserProfile

llm/client.py            LLMClient + MockLLMClient (for tests)

memory/
  short_term.py          In-session dict (InMemoryStore)
  long_term.py           Persistent SQLite-backed memory

notifications/notifier.py  Booking confirmations (print + log)

agents/
  base.py                BaseAgent ABC
  property_search_agent.py
  booking_agent.py
  recommendation_agent.py

coordinator/
  intent_classifier.py   LLM → classified intent (JSON-only)
  agent_registry.py      Intent → agent sequence (dict lookup)
  context_builder.py     Assembles session_context per agent
  coordinator.py         8-step orchestration handle()

tests/
  conftest.py            Shared fixtures (in-memory DB, MockLLMClient)
  unit/                  Per-agent isolation tests
  integration/           Coordinator routing + memory tests
  e2e/                   Full 3-turn conversation test
```

## Architecture Summary

Every message enters through the **Coordinator**, which:
1. Classifies intent via LLM (returns JSON)
2. Resolves which agent(s) to call (pure dict lookup)
3. Builds context for each agent from session + long-term memory
4. Runs agents **sequentially**, threading output between them
5. Persists memory updates
6. Fires notifications
7. Synthesises a single coherent response

Agents are **stateless per call** — they never hold conversational state,
never call each other, and never call the notification service.

See `architecture.md` for the full design document.
