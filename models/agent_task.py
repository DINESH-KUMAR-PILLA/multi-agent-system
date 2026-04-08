from dataclasses import dataclass, field


@dataclass
class AgentTask:
    """
    The single input contract for every agent.

    Constructed by the Coordinator before calling agent.execute().
    Agents must not modify this object.

    Fields:
        task_id             — UUID, ties logs and results together for tracing
        agent_name          — which agent this task is for
        user_id             — always present; agents use this for all DB queries
        intent              — the classified intent label (e.g. "book_viewing")
        raw_message         — the user's original text this turn
        parameters          — entities extracted by IntentClassifier
                              (e.g. {city, bedrooms, date, time, property_id})
        session_context     — short-term memory snapshot + user profile + prior results
                              passed down from the Coordinator
        conversation_history — list of {role, content} dicts for this session
    """
    task_id: str
    agent_name: str
    user_id: str
    intent: str
    raw_message: str
    parameters: dict = field(default_factory=dict)
    session_context: dict = field(default_factory=dict)
    conversation_history: list[dict] = field(default_factory=list)
