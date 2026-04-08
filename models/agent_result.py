from dataclasses import dataclass, field


@dataclass
class AgentResult:
    """
    The single output contract for every agent.

    Returned by agent.execute() and consumed exclusively by the Coordinator.
    Agents must never call other agents; they return results and let the
    Coordinator decide what to do next.

    Fields:
        task_id          — mirrors AgentTask.task_id for traceability
        agent_name       — which agent produced this result
        success          — False when the agent could not fulfil the request
        data             — structured payload; shape varies by agent:
                             PropertySearch: {properties, total_found, filters_applied}
                             Booking:        {booking, action, conflict, available_slots}
                             Recommendation: {recommendations, reasoning, signals_used}
        natural_response — LLM-generated human-readable text ready to show the user
                           (for single-agent turns this is returned directly;
                            for multi-agent turns the Coordinator synthesises)
        memory_updates   — list of {key, value, source, agent} dicts the Coordinator
                           should persist to long_term_memory after this turn
        errors           — empty list on success; human-readable error strings on failure
        metadata         — {send_notification: bool, timing_ms: int, ...}
                           send_notification=True signals the Coordinator to fire a
                           booking confirmation — agents never call NotificationService
    """
    task_id: str
    agent_name: str
    success: bool
    data: dict = field(default_factory=dict)
    natural_response: str = ""
    memory_updates: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
