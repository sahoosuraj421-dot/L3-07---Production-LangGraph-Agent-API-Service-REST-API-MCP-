"""Sample client demonstrating REST, SSE streaming, WebSocket streaming, and lifecycle tracking."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _print_section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def run_with_client(client: httpx.Client, base_url: str = "") -> None:
    _print_section("1. Health Check (GET /health)")
    health = client.get(f"{base_url}/health")
    print(json.dumps(health.json(), indent=2))

    _print_section("2. MCP Tool Discovery (GET /tools)")
    tools = client.get(f"{base_url}/tools")
    print(json.dumps(tools.json(), indent=2))

    _print_section("3. Synchronous Agent Execution (POST /agent/chat)")
    chat_resp = client.post(
        f"{base_url}/agent/chat",
        json={"session_id": "sample-session-01", "message": "lookup Alice"},
    )
    chat_json = chat_resp.json()
    print(json.dumps(chat_json, indent=2))

    _print_section("4. SSE Streaming Execution (POST /agent/chat/stream)")
    with client.stream(
        "POST",
        f"{base_url}/agent/chat/stream",
        json={"session_id": "sample-session-01", "message": "calculate (25 * 4) + 18"},
    ) as stream_resp:
        for line in stream_resp.iter_lines():
            if line:
                print(line)
            else:
                print()

    _print_section("5. Lifecycle Tracking Audit (GET /agent/runs/{run_id})")
    run_id = chat_json["run_id"]
    run_detail = client.get(f"{base_url}/agent/runs/{run_id}")
    print(json.dumps(run_detail.json(), indent=2))

    _print_section("6. Structured Validation Error (POST /agent/chat)")
    err_resp = client.post(
        f"{base_url}/agent/chat",
        json={"session_id": "invalid session!", "message": "   "},
    )
    print(f"HTTP Status: {err_resp.status_code}")
    print(json.dumps(err_resp.json(), indent=2))


def run_in_process() -> None:
    os.environ.setdefault("LLM_PROVIDER", "mock")
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as test_client:
        run_with_client(test_client)

        _print_section("7. WebSocket Streaming (WS /agent/ws)")
        with test_client.websocket_connect("/agent/ws") as ws:
            ws.send_json({"session_id": "sample-session-01", "message": "explain mcp"})
            while True:
                frame: dict[str, Any] = ws.receive_json()
                print(json.dumps(frame))
                if frame["event"] in ("run_completed", "error"):
                    break


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sample API calls against the LangGraph + MCP service.")
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
        help="Running API base URL (default: http://localhost:8000).",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run against FastAPI TestClient in-process without starting uvicorn.",
    )
    args = parser.parse_args()

    if args.in_process:
        run_in_process()
    else:
        with httpx.Client(timeout=30.0) as client:
            run_with_client(client, base_url=args.base_url.rstrip("/"))


if __name__ == "__main__":
    main()
