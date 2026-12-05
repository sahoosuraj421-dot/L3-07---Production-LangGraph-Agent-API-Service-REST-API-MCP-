"""Core domain tool implementations backing the MCP server."""

from __future__ import annotations

import ast
import operator
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MAX_EXPRESSION_LENGTH = 200
_MAX_EXPONENT = 100


def _eval_ast_node(node: ast.AST) -> float | int:
    """Recursively evaluate a restricted arithmetic AST node."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError("Only numeric literals are allowed.")

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPERATORS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_ast_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPERATORS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"Exponent magnitude cannot exceed {_MAX_EXPONENT}.")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("Division by zero is not allowed.")
        return op_fn(left, right)

    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def calculator(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression using AST parsing."""
    cleaned = (expression or "").strip()
    if not cleaned:
        raise ValueError("Expression cannot be empty.")
    if len(cleaned) > _MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression exceeds {_MAX_EXPRESSION_LENGTH} characters.")

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid arithmetic syntax: {exc.msg}") from exc

    result = _eval_ast_node(tree)
    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return str(result)


def get_time(tz: str = "UTC") -> str:
    """Return the current ISO-8601 timestamp for the requested IANA timezone."""
    tz_name = (tz or "UTC").strip()
    if tz_name.upper() == "UTC":
        return datetime.now(timezone.utc).isoformat()
    try:
        zone = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown timezone: '{tz_name}'. Use an IANA name like 'UTC' or 'Asia/Kolkata'.") from exc
    return datetime.now(zone).isoformat()


KNOWLEDGE: dict[str, str] = {
    "langgraph": (
        "LangGraph is a framework for building stateful, multi-step AI agent workflows "
        "using directed graphs, persistent checkpointers, and streaming execution."
    ),
    "mcp": (
        "MCP (Model Context Protocol) is an open protocol that standardizes how AI "
        "applications discover and invoke external tools, resources, and prompts over "
        "transports such as stdio and Streamable HTTP."
    ),
    "fastapi": (
        "FastAPI is a modern, high-performance Python web framework built on Starlette "
        "and Pydantic with automatic OpenAPI schema generation and async streaming support."
    ),
    "sse": (
        "Server-Sent Events (SSE) is an HTTP streaming protocol (text/event-stream) "
        "for pushing real-time lifecycle updates and token chunks from server to client."
    ),
}


def knowledge_search(query: str) -> str:
    """Search the internal knowledge base for matching topics."""
    cleaned = (query or "").strip().lower()
    if not cleaned:
        raise ValueError("Query cannot be empty.")

    matches = [
        f"{topic.upper()}: {summary}"
        for topic, summary in KNOWLEDGE.items()
        if topic in cleaned or any(word in summary.lower() for word in cleaned.split() if len(word) > 3)
    ]
    if matches:
        return "\n".join(matches)
    return f"No knowledge found for query: '{query.strip()}'."


EMPLOYEES: dict[str, dict[str, str]] = {
    "alice": {"name": "Alice Johnson", "role": "Staff AI Engineer", "team": "Agent Platform", "email": "alice@example.com"},
    "bob": {"name": "Bob Smith", "role": "Backend Architect", "team": "Core API", "email": "bob@example.com"},
    "carol": {"name": "Carol Lee", "role": "MLOps Lead", "team": "Infrastructure", "email": "carol@example.com"},
}


def employee_lookup(name: str) -> str:
    """Look up an employee record in the directory by full or partial name."""
    cleaned = (name or "").strip().lower()
    if not cleaned:
        raise ValueError("Employee name cannot be empty.")

    for key, record in EMPLOYEES.items():
        if cleaned in key or cleaned in record["name"].lower():
            return (
                f"{record['name']} | Role: {record['role']} | "
                f"Team: {record['team']} | Email: {record['email']}"
            )
    return f"No employee matching '{name.strip()}' found in directory."
