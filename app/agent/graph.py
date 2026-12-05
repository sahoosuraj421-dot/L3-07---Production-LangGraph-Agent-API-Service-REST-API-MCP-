"""LangGraph stateful agent workflow backed by MCP tool execution."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.agent.llm import generate_response
from app.agent.state import AgentState
from app.mcp.client import MCPClientManager

_MATH_EXPR_RE = re.compile(r"^[0-9\s+\-*/().%]+$")
_KNOWLEDGE_KEYWORDS = ("langgraph", "mcp", "model context protocol", "fastapi", "sse", "server-sent events", "knowledge")
_EMPLOYEE_KEYWORDS = ("employee", "directory", "lookup", "who is", "staff")
_TIME_KEYWORDS = ("time", "clock", "current time", "what time", "now in")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extract_math_expression(message: str) -> str:
    cleaned = re.sub(
        r"^(?:please\s+)?(?:calculate|compute|eval|evaluate|what\s+is|solve)\s+",
        "",
        message.strip(),
        flags=re.IGNORECASE,
    ).strip()
    cleaned = cleaned.rstrip("?").strip()
    return cleaned


def _extract_employee_name(message: str) -> str:
    cleaned = re.sub(
        r"^(?:please\s+)?(?:lookup|look\s+up|find|search|who\s+is|employee\s+lookup(?:\s+for)?)\s+",
        "",
        message.strip(),
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(r"\b(?:in\s+(?:the\s+)?directory|employee)\b", "", cleaned, flags=re.IGNORECASE).strip(" ?.")
    return cleaned or message.strip()


def build_agent_graph(mcp_client: MCPClientManager):
    """Compile and return the async LangGraph agent backed by the given MCP client."""

    async def classify_node(state: AgentState) -> dict[str, Any]:
        raw_message = state["user_message"].strip()
        lower = raw_message.lower()
        tz = state.get("timezone") or "UTC"

        route = "chat"
        tool_name = ""
        tool_args: dict[str, Any] = {}

        if (
            any(lower.startswith(prefix) for prefix in ("calculate", "compute", "solve"))
            or "calculate " in lower
            or (_MATH_EXPR_RE.match(raw_message) and any(op in raw_message for op in "+-*/%"))
        ):
            route = "calculator"
            tool_name = "calculator"
            tool_args = {"expression": _extract_math_expression(raw_message)}
        elif any(kw in lower for kw in _TIME_KEYWORDS):
            route = "time"
            tool_name = "current_time"
            tool_args = {"tz": tz}
        elif any(kw in lower for kw in _KNOWLEDGE_KEYWORDS):
            route = "knowledge"
            tool_name = "knowledge_search"
            tool_args = {"query": raw_message}
        elif any(kw in lower for kw in _EMPLOYEE_KEYWORDS):
            route = "employee"
            tool_name = "employee_lookup"
            tool_args = {"name": _extract_employee_name(raw_message)}

        events = list(state.get("events") or [])
        events.append(
            {
                "step": "classify",
                "status": "completed",
                "timestamp": _now_iso(),
                "detail": f"Classified route='{route}'" + (f", mcp_tool='{tool_name}'" if tool_name else ""),
            }
        )
        return {
            "route": route,
            "tool_name": tool_name,
            "tool_args": tool_args,
            "events": events,
        }

    def route_selector(state: AgentState) -> str:
        return "mcp_tool" if state.get("tool_name") else "chat"

    async def mcp_tool_node(state: AgentState) -> dict[str, Any]:
        tool_name = state["tool_name"]
        tool_args = dict(state.get("tool_args") or {})
        record = await mcp_client.call_tool(tool_name, tool_args)

        tool_calls = list(state.get("tool_calls") or [])
        tool_calls.append(record.model_dump())

        events = list(state.get("events") or [])
        events.append(
            {
                "step": f"mcp_tool:{tool_name}",
                "status": "completed",
                "timestamp": _now_iso(),
                "detail": f"Executed MCP tool '{tool_name}' in {record.duration_ms} ms.",
            }
        )
        return {
            "tool_result": record.output,
            "tool_calls": tool_calls,
            "events": events,
        }

    async def chat_node(state: AgentState) -> dict[str, Any]:
        history = list(state.get("history") or [])
        reply = await generate_response(state["user_message"], history=history)
        events = list(state.get("events") or [])
        events.append(
            {
                "step": "chat",
                "status": "completed",
                "timestamp": _now_iso(),
                "detail": "Generated conversational LLM response.",
            }
        )
        return {
            "tool_result": reply,
            "events": events,
        }

    async def final_node(state: AgentState) -> dict[str, Any]:
        route = state.get("route", "chat")
        raw_result = state.get("tool_result", "")
        if route == "calculator":
            expr = (state.get("tool_args") or {}).get("expression", "")
            final_answer = f"Calculation result for `{expr}`: {raw_result}"
        elif route == "time":
            tz = (state.get("tool_args") or {}).get("tz", "UTC")
            final_answer = f"Current time ({tz}): {raw_result}"
        else:
            final_answer = raw_result

        history = list(state.get("history") or [])
        history.append({"role": "user", "content": state["user_message"]})
        history.append({"role": "assistant", "content": final_answer})

        events = list(state.get("events") or [])
        events.append(
            {
                "step": "final",
                "status": "completed",
                "timestamp": _now_iso(),
                "detail": "Final response assembled.",
            }
        )
        return {
            "final_answer": final_answer,
            "history": history[-20:],
            "events": events,
        }

    builder = StateGraph(AgentState)
    builder.add_node("classify", classify_node)
    builder.add_node("mcp_tool", mcp_tool_node)
    builder.add_node("chat", chat_node)
    builder.add_node("final", final_node)

    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        route_selector,
        {
            "mcp_tool": "mcp_tool",
            "chat": "chat",
        },
    )
    builder.add_edge("mcp_tool", "final")
    builder.add_edge("chat", "final")
    builder.add_edge("final", END)

    checkpointer = InMemorySaver()
    return builder.compile(checkpointer=checkpointer)
