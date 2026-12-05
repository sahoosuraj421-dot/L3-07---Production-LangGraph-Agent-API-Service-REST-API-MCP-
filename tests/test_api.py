"""End-to-end integration tests for the Production LangGraph + MCP REST & Streaming API."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Ensure workspace root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("LLM_PROVIDER", "mock")

from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_health_and_mcp_tools_discovery(client: TestClient) -> None:
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "text/html" in root_resp.headers["content-type"]
    assert "Production LangGraph Agent API" in root_resp.text

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "healthy"
    assert health["mcp_connected"] is True
    assert health["mcp_tools_count"] == 4

    tools_resp = client.get("/tools")
    assert tools_resp.status_code == 200
    tools_payload = tools_resp.json()
    assert tools_payload["server_name"] == "ProductionTools"
    names = {tool["name"] for tool in tools_payload["tools"]}
    assert names == {"calculator", "current_time", "knowledge_search", "employee_lookup"}


def test_agent_chat_mcp_routes_and_lifecycle(client: TestClient) -> None:
    # 1. Calculator MCP tool
    calc_resp = client.post(
        "/agent/chat",
        json={"session_id": "test-session-1", "message": "calculate (25 * 4) + 18"},
    )
    assert calc_resp.status_code == 200
    calc_data = calc_resp.json()
    assert calc_data["success"] is True
    assert calc_data["route"] == "calculator"
    assert "118" in calc_data["response"]
    assert calc_data["tool_calls"][0]["tool_name"] == "calculator"
    assert calc_data["tool_calls"][0]["output"] == "118"

    # Verify execution lifecycle tracking
    run_id = calc_data["run_id"]
    run_resp = client.get(f"/agent/runs/{run_id}")
    assert run_resp.status_code == 200
    run_data = run_resp.json()
    assert run_data["status"] == "completed"
    assert run_data["route"] == "calculator"
    assert len(run_data["events"]) >= 4
    assert run_data["tool_calls"][0]["tool_name"] == "calculator"

    # 2. Time MCP tool
    time_resp = client.post(
        "/agent/chat",
        json={"session_id": "test-session-1", "message": "what is the current time?", "timezone": "UTC"},
    )
    assert time_resp.status_code == 200
    assert time_resp.json()["route"] == "time"
    assert time_resp.json()["tool_calls"][0]["tool_name"] == "current_time"

    # 3. Knowledge search MCP tool
    kb_resp = client.post(
        "/agent/chat",
        json={"session_id": "test-session-1", "message": "explain langgraph"},
    )
    assert kb_resp.status_code == 200
    assert kb_resp.json()["route"] == "knowledge"
    assert "LangGraph" in kb_resp.json()["response"]
    assert kb_resp.json()["tool_calls"][0]["tool_name"] == "knowledge_search"

    # 4. Employee lookup MCP tool
    emp_resp = client.post(
        "/agent/chat",
        json={"session_id": "test-session-1", "message": "lookup Alice"},
    )
    assert emp_resp.status_code == 200
    assert emp_resp.json()["route"] == "employee"
    assert "Alice Johnson" in emp_resp.json()["response"]
    assert emp_resp.json()["tool_calls"][0]["tool_name"] == "employee_lookup"

    # Knowledge search takes precedence over "who is" when asking about KB topics
    kb_who = client.post(
        "/agent/chat",
        json={"session_id": "test-session-1", "message": "who is LangGraph?"},
    )
    assert kb_who.status_code == 200
    assert kb_who.json()["route"] == "knowledge"

    # 5. Session history reflects all turns
    hist_resp = client.get("/agent/sessions/test-session-1")
    assert hist_resp.status_code == 200
    hist_data = hist_resp.json()
    assert hist_data["turn_count"] == 5


def test_chat_route_and_session_memory(client: TestClient) -> None:
    resp1 = client.post(
        "/agent/chat",
        json={"session_id": "chat-mem-1", "message": "Hello there!"},
    )
    assert resp1.status_code == 200
    assert resp1.json()["route"] == "chat"
    assert resp1.json()["tool_calls"] == []

    resp2 = client.post(
        "/agent/chat",
        json={"session_id": "chat-mem-1", "message": "What did we talk about?"},
    )
    assert resp2.status_code == 200
    assert resp2.json()["route"] == "chat"

    hist = client.get("/agent/sessions/chat-mem-1").json()
    assert hist["turn_count"] == 2


def test_validation_and_structured_errors(client: TestClient) -> None:
    # Blank message -> 422 VALIDATION_ERROR
    bad_msg = client.post("/agent/chat", json={"session_id": "valid-1", "message": "   "})
    assert bad_msg.status_code == 422
    err = bad_msg.json()
    assert err["success"] is False
    assert err["error"]["code"] == "VALIDATION_ERROR"
    assert err["error"]["request_id"]

    # Invalid session_id -> 422 VALIDATION_ERROR
    bad_sess = client.post("/agent/chat", json={"session_id": "bad session!", "message": "hello"})
    assert bad_sess.status_code == 422
    assert bad_sess.json()["error"]["code"] == "VALIDATION_ERROR"

    # Unsafe/invalid math expression -> structured MCP_TOOL_ERROR and failed lifecycle run
    div_zero = client.post("/agent/chat", json={"session_id": "err-session", "message": "calculate 10 / 0"})
    assert div_zero.status_code == 422
    div_err = div_zero.json()
    assert div_err["success"] is False
    assert div_err["error"]["code"] == "MCP_TOOL_ERROR"

    runs_resp = client.get("/agent/runs", params={"session_id": "err-session", "status": "failed"})
    assert runs_resp.status_code == 200
    assert runs_resp.json()["count"] >= 1
    assert runs_resp.json()["runs"][0]["status"] == "failed"

    # Missing run -> 404 RUN_NOT_FOUND
    missing = client.get("/agent/runs/run_doesnotexist")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "RUN_NOT_FOUND"


def test_sse_streaming_endpoint(client: TestClient) -> None:
    with client.stream(
        "POST",
        "/agent/chat/stream",
        json={"session_id": "stream-session-1", "message": "calculate 12 * 12"},
    ) as response:
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        raw = response.read().decode("utf-8")

    events = _parse_sse(raw)
    event_names = [name for name, _ in events]
    assert event_names[0] == "run_started"
    assert "lifecycle" in event_names
    assert "tool_call" in event_names
    assert "token" in event_names
    assert event_names[-1] == "run_completed"

    completed_payload = events[-1][1]
    assert completed_payload["status"] == "completed"
    assert "144" in completed_payload["response"]
    assert completed_payload["tool_calls"][0]["tool_name"] == "calculator"


def test_websocket_streaming_endpoint(client: TestClient) -> None:
    with client.websocket_connect("/agent/ws") as ws:
        # Valid request
        ws.send_json({"session_id": "ws-session-1", "message": "lookup Bob"})
        received: list[dict] = []
        while True:
            frame = ws.receive_json()
            received.append(frame)
            if frame["event"] in ("run_completed", "error"):
                break

        names = [item["event"] for item in received]
        assert names[0] == "run_started"
        assert "tool_call" in names
        assert "token" in names
        assert names[-1] == "run_completed"
        assert "Bob Smith" in received[-1]["data"]["response"]

        # Invalid payload returns structured error frame without crashing socket
        ws.send_json({"session_id": "bad session", "message": ""})
        err_frame = ws.receive_json()
        assert err_frame["event"] == "error"
        assert err_frame["data"]["code"] == "VALIDATION_ERROR"
