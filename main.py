"""
Property Intelligence Platform — CLI Entry Point

Usage:
    python main.py --user-id user_001
    python main.py --user-id alice --name "Alice"

Session isolation:
    Each --user-id gets its own InMemoryStore and LongTermMemory.
    Two concurrent sessions with different user IDs never share state.

Multi-user example:
    Terminal 1: python main.py --user-id alice
    Terminal 2: python main.py --user-id bob
    → Completely independent sessions and histories.

Type 'exit', 'quit', or 'bye' to end the session.
"""
import argparse
import os
import sys

import config
from agents.booking_agent import BookingAgent
from agents.property_search_agent import PropertySearchAgent
from agents.recommendation_agent import RecommendationAgent
from coordinator.agent_registry import AgentRegistry
from coordinator.coordinator import Coordinator
from db.connection import get_connection
from db.seed_data import seed
from db.users_repo import get_or_create_user
from llm.client import LLMClient
from memory.long_term import LongTermMemory
from memory.short_term import InMemoryStore
from notifications.notifier import NotificationService


BANNER = """\
╔══════════════════════════════════════════════════╗
║    Property Intelligence Platform  🏠            ║
║    UK Real Estate · Powered by Claude            ║
╚══════════════════════════════════════════════════╝
"""


def build_coordinator(conn, llm) -> Coordinator:
    """Wire all components.  Everything is explicit constructor injection."""
    notifier = NotificationService(conn=conn)

    search_agent = PropertySearchAgent(llm=llm, conn=conn)
    booking_agent = BookingAgent(llm=llm, conn=conn)
    recommendation_agent = RecommendationAgent(llm=llm, conn=conn)

    registry = AgentRegistry()
    registry.register("property_search", search_agent)
    registry.register("booking", booking_agent)
    registry.register("recommendation", recommendation_agent)

    return Coordinator(
        llm=llm,
        registry=registry,
        conn=conn,
        notifier=notifier,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Property Intelligence Platform — conversational real estate assistant"
    )
    parser.add_argument(
        "--user-id",
        required=True,
        help="Unique user identifier (e.g. user_001, alice)",
    )
    parser.add_argument(
        "--name",
        default="",
        help="Display name for new users (optional)",
    )
    parser.add_argument(
        "--db",
        default=config.DB_PATH,
        help=f"SQLite database path (default: {config.DB_PATH})",
    )
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        print(
            "ERROR: ANTHROPIC_API_KEY environment variable is not set.\n"
            "Export it before running:\n"
            "  export ANTHROPIC_API_KEY=your_key_here",
            file=sys.stderr,
        )
        sys.exit(1)

    # ── Infrastructure setup ─────────────────────────────────────────
    conn = get_connection(args.db)
    seed(conn)

    # ── User setup ───────────────────────────────────────────────────
    user = get_or_create_user(conn, args.user_id, name=args.name)

    # ── LLM + Coordinator ────────────────────────────────────────────
    llm = LLMClient(model=config.MODEL, api_key=api_key)
    coordinator = build_coordinator(conn, llm)

    # ── Per-session state ────────────────────────────────────────────
    session_store = InMemoryStore(user_id=args.user_id)
    long_term_memory = LongTermMemory(conn=conn, user_id=args.user_id)
    conversation_history: list[dict] = []

    # ── Welcome ──────────────────────────────────────────────────────
    print(BANNER)
    try:
        welcome = coordinator.build_welcome_message(args.user_id)
        print(f"Assistant: {welcome}\n")
    except Exception:
        name = user.get("name", args.user_id)
        print(f"Assistant: Welcome{', ' + name if name else ''}! How can I help you today?\n")

    # ── REPL ─────────────────────────────────────────────────────────
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "bye"):
            print("Assistant: Goodbye! Good luck with your property search.")
            break

        try:
            response = coordinator.handle(
                user_message=user_input,
                user_id=args.user_id,
                session_store=session_store,
                long_term_memory=long_term_memory,
                conversation_history=conversation_history,
            )
            print(f"\nAssistant: {response}\n")
        except Exception as exc:
            # The REPL must never die from a single bad turn
            print(f"\n[System] Something went wrong: {exc}\n")


if __name__ == "__main__":
    main()
