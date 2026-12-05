"""MCP tool server exposing production tools over Model Context Protocol (v2)."""

from __future__ import annotations

import argparse
from mcp.server.mcpserver import MCPServer

from app.mcp.tools import (
    calculator,
    employee_lookup as lookup_employee,
    get_time,
    knowledge_search as search_knowledge,
)

mcp = MCPServer("ProductionTools")


@mcp.tool(
    name="calculator",
    description="Safely evaluate an arithmetic expression such as '(12 + 8) * 3 / 2'.",
)
def calculator_tool(expression: str) -> str:
    """Evaluate an arithmetic expression safely."""
    return calculator(expression)


@mcp.tool(
    name="current_time",
    description="Get the current ISO-8601 timestamp in the requested IANA timezone (default: UTC).",
)
def current_time_tool(tz: str = "UTC") -> str:
    """Return the current timestamp."""
    return get_time(tz)


@mcp.tool(
    name="knowledge_search",
    description="Search the internal technical knowledge base (LangGraph, MCP, FastAPI, SSE).",
)
def knowledge_search_tool(query: str) -> str:
    """Search the knowledge base."""
    return search_knowledge(query)


@mcp.tool(
    name="employee_lookup",
    description="Look up an employee in the company directory by name (e.g., Alice, Bob, Carol).",
)
def employee_lookup_tool(name: str) -> str:
    """Look up an employee by name."""
    return lookup_employee(name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ProductionTools MCP server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default="stdio",
        help="MCP transport mode (default: stdio).",
    )
    args = parser.parse_args()
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
