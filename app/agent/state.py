"""LangGraph agent state definition."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    """Typed state passed across LangGraph nodes during agent execution."""

    run_id: str
    session_id: str
    user_message: str
    timezone: str
    route: str
    tool_name: str
    tool_args: dict[str, Any]
    tool_result: str
    tool_calls: list[dict[str, Any]]
    final_answer: str
    history: list[dict[str, str]]
    events: list[dict[str, Any]]
