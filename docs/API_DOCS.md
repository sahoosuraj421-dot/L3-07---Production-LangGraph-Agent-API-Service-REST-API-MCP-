# API Documentation

**Service:** Production LangGraph Agent API (`v1.0.0`)  
**Base URL:** `http://localhost:8000`  
**OpenAPI Interactive Docs:** `/docs` (Swagger UI) and `/redoc` (ReDoc)

---

## Common Headers

| Header | Direction | Description |
| :--- | :--- | :--- |
| `Content-Type` | Request | `application/json` for POST endpoints |
| `X-Request-ID` | Request / Response | Optional client correlation ID; auto-generated (`req_<hex>`) if omitted and echoed in responses |
| `X-Process-Time-Ms` | Response | Server processing duration in milliseconds |

---

## Endpoints Overview

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Service readiness, MCP connection status, LLM mode, and active run metrics |
| `GET /tools` | Dynamically list tools exposed by the connected MCP server |
| `POST /agent/chat` | Synchronous REST execution of the LangGraph agent |
| `POST /agent/chat/stream` | Server-Sent Events (SSE) streaming execution |
| `WS /agent/ws` | WebSocket bi-directional streaming execution |
| `GET /agent/runs/{run_id}` | Retrieve full lifecycle record for a specific run |
| `GET /agent/runs` | List recent execution runs with optional filters |
| `GET /agent/sessions/{session_id}` | Retrieve conversation turns for a session |

---

## 1. Health Check

### `GET /health`

Returns liveness, MCP tool server status, configured LLM mode, and runtime metrics.

**Response (`200 OK`):**
```json
{
  "status": "healthy",
  "service": "Production LangGraph Agent API",
  "version": "1.0.0",
  "mcp_connected": true,
  "mcp_tools_count": 4,
  "llm_mode": "mock",
  "active_runs": 0,
  "total_runs": 12,
  "uptime_seconds": 45.18
}
```

---

## 2. MCP Tool Discovery

### `GET /tools`

Queries the connected MCP server (`ProductionTools`) for registered tools and their JSON input schemas.

**Query Parameters:**
- `refresh` (`boolean`, default `false`): Bypass cache and re-query `session.list_tools()` from the MCP server.

**Response (`200 OK`):**
```json
{
  "success": true,
  "server_name": "ProductionTools",
  "transport": "stdio",
  "tools": [
    {
      "name": "calculator",
      "description": "Safely evaluate an arithmetic expression such as '(12 + 8) * 3 / 2'.",
      "input_schema": {
        "properties": {
          "expression": { "title": "Expression", "type": "string" }
        },
        "required": ["expression"],
        "title": "calculator_toolArguments",
        "type": "object"
      }
    }
  ]
}
```

---

## 3. Execute Agent (Synchronous REST)

### `POST /agent/chat`

Runs the LangGraph workflow (`classify -> mcp_tool | chat -> final`) and returns the final answer along with tool call telemetry and `run_id`.

**Request Schema (`AgentChatRequest`):**

| Field | Type | Constraints | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `session_id` | `string` | Required, 1–128 chars, `^[a-zA-Z0-9._:-]+$` | — | Conversation session identifier |
| `message` | `string` | Required, 1–4000 chars, non-blank | — | User prompt or instruction |
| `timezone` | `string` | 1–64 chars | `"UTC"` | IANA timezone used for time queries |
| `metadata` | `object` | `dict[str, str]`, max 20 keys | `{}` | Optional metadata attached to run lifecycle |

**Request Example:**
```json
{
  "session_id": "user-session-001",
  "message": "calculate (25 * 4) + 18",
  "timezone": "UTC",
  "metadata": { "source": "docs-example" }
}
```

**Response (`200 OK` - `AgentChatResponse`):**
```json
{
  "success": true,
  "run_id": "run_8a9f23c1b4e2",
  "request_id": "req_31d4a7c89012",
  "session_id": "user-session-001",
  "status": "completed",
  "route": "calculator",
  "response": "Calculation result for `(25 * 4) + 18`: 118",
  "tool_calls": [
    {
      "tool_name": "calculator",
      "arguments": { "expression": "(25 * 4) + 18" },
      "output": "118",
      "is_error": false,
      "duration_ms": 4.21
    }
  ],
  "duration_ms": 11.45,
  "timestamp": "2026-12-04T11:25:00.123456+00:00"
}
```

---

## 4. Execute Agent (SSE Streaming)

### `POST /agent/chat/stream`

Accepts the same `AgentChatRequest` JSON body and returns `Content-Type: text/event-stream`.

**Emitted SSE Event Types:**

| Event | Payload Fields | Description |
| :--- | :--- | :--- |
| `run_started` | `run_id`, `request_id`, `session_id`, `status`, `timestamp` | Execution started |
| `lifecycle` | `run_id`, `step`, `status`, `timestamp`, `detail` | Graph node transition (`classify`, `mcp_tool:<name>`, `chat`, `final`) |
| `tool_call` | `run_id`, `tool_name`, `arguments`, `output`, `is_error`, `duration_ms` | MCP tool invocation result & latency |
| `token` | `run_id`, `index`, `content` | Incremental response text chunk |
| `run_completed` | `run_id`, `request_id`, `session_id`, `status`, `route`, `response`, `tool_calls`, `duration_ms`, `timestamp` | Final summary frame |
| `error` | `code`, `message`, `details`, `request_id`, `run_id`, `timestamp` | Structured error if execution fails mid-stream |

---

## 5. Execute Agent (WebSocket Streaming)

### `WS /agent/ws`

Connect via WebSocket (`ws://localhost:8000/agent/ws`) and send JSON messages matching `AgentChatRequest`.

Each server frame is JSON:
```json
{
  "event": "run_started | lifecycle | tool_call | token | run_completed | error",
  "data": { ... }
}
```

Invalid JSON or schema validation errors emit an `"event": "error"` frame without closing the WebSocket connection.

---

## 6. Execution Lifecycle Tracking

### `GET /agent/runs/{run_id}`

Returns the complete `ExecutionRun` audit record (`queued -> running -> completed | failed`), including all `events` and `tool_calls`. Returns `404` (`RUN_NOT_FOUND`) if not found.

### `GET /agent/runs`

Lists recent runs (newest first).

**Query Parameters:**
- `session_id` (`string`, optional): Filter by session ID
- `status` (`string`, optional): `queued`, `running`, `completed`, or `failed`
- `limit` (`integer`, 1–200, default `50`): Max results

### `GET /agent/sessions/{session_id}`

Returns all recorded conversation turns (`run_id`, `user_message`, `assistant_response`, `route`, `timestamp`) for a session.

---

## 7. Structured Error Responses

All non-2xx HTTP responses return `ErrorResponse`:

```json
{
  "success": false,
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Request validation failed.",
    "details": [...],
    "request_id": "req_7b2e19c4d110",
    "run_id": null,
    "timestamp": "2026-12-04T11:25:01.000000+00:00"
  }
}
```

### Error Code Reference

| HTTP Status | Code | Cause |
| :--- | :--- | :--- |
| `404` | `RUN_NOT_FOUND` | Unknown `run_id` requested |
| `422` | `VALIDATION_ERROR` | Invalid request body / field constraint violation |
| `422` | `MCP_TOOL_ERROR` | MCP tool rejected invalid inputs (e.g., division by zero, unknown timezone) |
| `502` | `GEMINI_API_ERROR` / `HUGGINGFACE_API_ERROR` | Upstream LLM error when `LLM_STRICT=true` |
| `503` | `MCP_CONNECTION_FAILED` / `MCP_SERVER_NOT_FOUND` | MCP server unavailable |
| `504` | `MCP_TOOL_TIMEOUT` | MCP tool exceeded execution timeout |
| `500` | `INTERNAL_SERVER_ERROR` | Unhandled server exception |
