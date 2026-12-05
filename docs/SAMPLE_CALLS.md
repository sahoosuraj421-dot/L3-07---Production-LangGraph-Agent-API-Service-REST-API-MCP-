# Sample API Calls & Streaming Output

Below are copy-pasteable `curl` commands and real captured outputs from running `python examples/sample_calls.py --in-process` against the Production LangGraph + MCP API Service.

---

## 1. Health & MCP Tool Discovery

### Request
```bash
curl -s http://localhost:8000/health | jq
curl -s http://localhost:8000/tools | jq
```

### Captured Output
```json
{
  "status": "healthy",
  "service": "Production LangGraph Agent API",
  "version": "1.0.0",
  "mcp_connected": true,
  "mcp_tools_count": 4,
  "llm_mode": "mock",
  "active_runs": 0,
  "total_runs": 0,
  "uptime_seconds": 1.11
}
```

---

## 2. Synchronous Execution (`POST /agent/chat`)

### Request
```bash
curl -s -X POST http://localhost:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "sample-session-01", "message": "lookup Alice"}' | jq
```

### Captured Output
```json
{
  "success": true,
  "run_id": "run_681e0ddd9490",
  "request_id": "req_87a1fb766d7f",
  "session_id": "sample-session-01",
  "status": "completed",
  "route": "employee",
  "response": "Alice Johnson | Role: Staff AI Engineer | Team: Agent Platform | Email: alice@example.com",
  "tool_calls": [
    {
      "tool_name": "employee_lookup",
      "arguments": {
        "name": "Alice"
      },
      "output": "Alice Johnson | Role: Staff AI Engineer | Team: Agent Platform | Email: alice@example.com",
      "is_error": false,
      "duration_ms": 65.72
    }
  ],
  "duration_ms": 73.56,
  "timestamp": "2026-12-04T11:23:03.719351+00:00"
}
```

---

## 3. SSE Streaming Output (`POST /agent/chat/stream`)

### Request
```bash
curl -N -X POST http://localhost:8000/agent/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"session_id": "sample-session-01", "message": "calculate (25 * 4) + 18"}'
```

### Captured Streaming Output (`text/event-stream`)
```text
event: run_started
data: {"run_id": "run_62fc0f477ced", "request_id": "req_591d2b5e1d2e", "session_id": "sample-session-01", "status": "running", "timestamp": "2026-12-04T11:23:03.723209+00:00"}

event: lifecycle
data: {"run_id": "run_62fc0f477ced", "step": "classify", "status": "completed", "timestamp": "2026-12-04T11:23:03.726358+00:00", "detail": "Route selected: 'calculator' (MCP tool: 'calculator')"}

event: lifecycle
data: {"run_id": "run_62fc0f477ced", "step": "mcp_tool:calculator", "status": "completed", "timestamp": "2026-12-04T11:23:03.729937+00:00", "detail": "Executed MCP tool 'calculator' in 2.65 ms."}

event: tool_call
data: {"run_id": "run_62fc0f477ced", "tool_name": "calculator", "arguments": {"expression": "(25 * 4) + 18"}, "output": "118", "is_error": false, "duration_ms": 2.65}

event: lifecycle
data: {"run_id": "run_62fc0f477ced", "step": "final", "status": "completed", "timestamp": "2026-12-04T11:23:03.731237+00:00", "detail": "Final response assembled."}

event: token
data: {"run_id": "run_62fc0f477ced", "index": 0, "content": "Calculation result for `(25 "}

event: token
data: {"run_id": "run_62fc0f477ced", "index": 1, "content": "* 4) + 18`: 118"}

event: run_completed
data: {"run_id": "run_62fc0f477ced", "request_id": "req_591d2b5e1d2e", "session_id": "sample-session-01", "status": "completed", "route": "calculator", "response": "Calculation result for `(25 * 4) + 18`: 118", "tool_calls": [{"tool_name": "calculator", "arguments": {"expression": "(25 * 4) + 18"}, "output": "118", "is_error": false, "duration_ms": 2.65}], "duration_ms": 37.63, "timestamp": "2026-12-04T11:23:03.760779+00:00"}
```

---

## 4. WebSocket Streaming Output (`WS /agent/ws`)

### Client Message
```json
{"session_id": "sample-session-01", "message": "explain mcp"}
```

### Captured Streaming Frames
```json
{"event": "run_started", "data": {"run_id": "run_6316804a3960", "request_id": "ws_f1f01a2e5291", "session_id": "sample-session-01", "status": "running", "timestamp": "2026-12-04T11:23:03.774923+00:00"}}
{"event": "lifecycle", "data": {"run_id": "run_6316804a3960", "step": "classify", "status": "completed", "timestamp": "2026-12-04T11:23:03.778049+00:00", "detail": "Route selected: 'knowledge' (MCP tool: 'knowledge_search')"}}
{"event": "lifecycle", "data": {"run_id": "run_6316804a3960", "step": "mcp_tool:knowledge_search", "status": "completed", "timestamp": "2026-12-04T11:23:03.781443+00:00", "detail": "Executed MCP tool 'knowledge_search' in 2.64 ms."}}
{"event": "tool_call", "data": {"run_id": "run_6316804a3960", "tool_name": "knowledge_search", "arguments": {"query": "explain mcp"}, "output": "MCP: MCP (Model Context Protocol) is an open protocol that standardizes how AI applications discover and invoke external tools, resources, and prompts over transports such as stdio and Streamable HTTP.", "is_error": false, "duration_ms": 2.64}}
{"event": "lifecycle", "data": {"run_id": "run_6316804a3960", "step": "final", "status": "completed", "timestamp": "2026-12-04T11:23:03.781963+00:00", "detail": "Final response assembled."}}
{"event": "token", "data": {"run_id": "run_6316804a3960", "index": 0, "content": "MCP: MCP (Model Context "}}
{"event": "token", "data": {"run_id": "run_6316804a3960", "index": 1, "content": "Protocol) is an open protocol "}}
{"event": "token", "data": {"run_id": "run_6316804a3960", "index": 2, "content": "that standardizes how AI "}}
{"event": "token", "data": {"run_id": "run_6316804a3960", "index": 3, "content": "applications discover and "}}
{"event": "token", "data": {"run_id": "run_6316804a3960", "index": 4, "content": "invoke external tools, resources, "}}
{"event": "token", "data": {"run_id": "run_6316804a3960", "index": 5, "content": "and prompts over transports "}}
{"event": "token", "data": {"run_id": "run_6316804a3960", "index": 6, "content": "such as stdio and Streamable "}}
{"event": "token", "data": {"run_id": "run_6316804a3960", "index": 7, "content": "HTTP."}}
{"event": "run_completed", "data": {"run_id": "run_6316804a3960", "request_id": "ws_f1f01a2e5291", "session_id": "sample-session-01", "status": "completed", "route": "knowledge", "response": "MCP: MCP (Model Context Protocol) is an open protocol that standardizes how AI applications discover and invoke external tools, resources, and prompts over transports such as stdio and Streamable HTTP.", "tool_calls": [{"tool_name": "knowledge_search", "arguments": {"query": "explain mcp"}, "output": "MCP: MCP (Model Context Protocol) is an open protocol that standardizes how AI applications discover and invoke external tools, resources, and prompts over transports such as stdio and Streamable HTTP.", "is_error": false, "duration_ms": 2.64}], "duration_ms": 141.36, "timestamp": "2026-12-04T11:23:03.916212+00:00"}}
```

---

## 5. Execution Lifecycle Audit (`GET /agent/runs/{run_id}`)

### Request
```bash
curl -s http://localhost:8000/agent/runs/run_681e0ddd9490 | jq
```

### Captured Output
```json
{
  "run_id": "run_681e0ddd9490",
  "request_id": "req_87a1fb766d7f",
  "session_id": "sample-session-01",
  "status": "completed",
  "route": "employee",
  "message": "lookup Alice",
  "final_answer": "Alice Johnson | Role: Staff AI Engineer | Team: Agent Platform | Email: alice@example.com",
  "tool_calls": [
    {
      "tool_name": "employee_lookup",
      "arguments": {
        "name": "Alice"
      },
      "output": "Alice Johnson | Role: Staff AI Engineer | Team: Agent Platform | Email: alice@example.com",
      "is_error": false,
      "duration_ms": 65.72
    }
  ],
  "events": [
    {
      "step": "request_received",
      "status": "queued",
      "timestamp": "2026-12-04T11:23:03.645688+00:00",
      "detail": "Execution queued for LangGraph agent."
    },
    {
      "step": "agent_execution",
      "status": "started",
      "timestamp": "2026-12-04T11:23:03.645762+00:00",
      "detail": "LangGraph execution started."
    },
    {
      "step": "classify",
      "status": "completed",
      "timestamp": "2026-12-04T11:23:03.719325+00:00",
      "detail": "Classified route='employee', mcp_tool='employee_lookup'"
    },
    {
      "step": "mcp_tool:employee_lookup",
      "status": "completed",
      "timestamp": "2026-12-04T11:23:03.719339+00:00",
      "detail": "Executed MCP tool 'employee_lookup' in 65.72 ms."
    },
    {
      "step": "final",
      "status": "completed",
      "timestamp": "2026-12-04T11:23:03.719346+00:00",
      "detail": "Final response assembled."
    },
    {
      "step": "agent_execution",
      "status": "completed",
      "timestamp": "2026-12-04T11:23:03.719351+00:00",
      "detail": "Completed in 73.56 ms."
    }
  ],
  "metadata": {},
  "created_at": "2026-12-04T11:23:03.645688+00:00",
  "started_at": "2026-12-04T11:23:03.645762+00:00",
  "completed_at": "2026-12-04T11:23:03.719351+00:00",
  "duration_ms": 73.56,
  "error": null
}
```

---

## 6. Structured Validation Error (`422 Unprocessable Content`)

### Request
```bash
curl -s -X POST http://localhost:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "invalid session!", "message": "   "}' | jq
```

### Captured Output
```json
{
  "success": false,
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Request validation failed.",
    "details": [
      {
        "type": "value_error",
        "loc": ["body", "session_id"],
        "msg": "Value error, session_id must contain only letters, digits, '.', '_', ':', or '-'.",
        "input": "invalid session!",
        "ctx": { "error": {} }
      },
      {
        "type": "value_error",
        "loc": ["body", "message"],
        "msg": "Value error, message must not be blank or whitespace only.",
        "input": "   ",
        "ctx": { "error": {} }
      }
    ],
    "request_id": "req_ba42467b5763",
    "run_id": null,
    "timestamp": "2026-12-04T11:23:03.769891+00:00"
  }
}
```
