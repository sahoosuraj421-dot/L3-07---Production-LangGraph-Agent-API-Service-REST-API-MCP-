<div align="center">

# 🤖 Production LangGraph Agent API Service

**A production-ready FastAPI service exposing a stateful LangGraph agent backed by a Model Context Protocol (MCP) tool server, real-time SSE & WebSocket streaming, strict Pydantic validation, structured errors, and full execution lifecycle tracking.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Stateful_Agent-1C3C3C?style=for-the-badge)](https://langchain-ai.github.io/langgraph/)
[![MCP](https://img.shields.io/badge/MCP-v2_stdio-6B4FBB?style=for-the-badge)](https://modelcontextprotocol.io/)
[![Streaming](https://img.shields.io/badge/Streaming-SSE_%26_WebSocket-FF6B35?style=for-the-badge)](#streaming-events)

[Overview](#-key-features) • [Architecture](#-architecture) • [Quick Start](#-quick-start) • [API Endpoints](#-api-endpoints) • [MCP Tools](#-mcp-tool-server) • [Testing](#-testing)

</div>

---

## ✨ Key Features

| Capability | Implementation |
| :--- | :--- |
| **🧠 Stateful LangGraph Agent** | Async `StateGraph` (`classify → mcp_tool \| chat → final`) with `InMemorySaver` checkpointing keyed by `session_id` (`app/agent/graph.py`, `app/agent/state.py`). |
| **🔌 Real MCP Tool Integration** | Persistent async `ClientSession` over `stdio_client` (`app/mcp/client.py`) connected to `MCPServer("ProductionTools")` (`app/mcp/server.py`) with dynamic tool discovery and per-call latency metrics. |
| **📡 Dual Streaming Protocols** | Real-time **Server-Sent Events** (`POST /agent/chat/stream`) and bi-directional **WebSocket** (`WS /agent/ws`) streaming lifecycle steps, tool calls, and output tokens. |
| **🛡️ Validation & Structured Errors** | Strict Pydantic v2 validation (`app/schemas.py`) and unified `ErrorResponse` envelopes (`code`, `message`, `details`, `request_id`, `run_id`, `timestamp`) across HTTP & WebSocket. |
| **📊 Execution Lifecycle Tracking** | Every request gets a tracked `run_id` transitioning through `queued → running → completed \| failed` with step events, tool telemetry, and session history (`app/lifecycle.py`). |
| **🌐 Resilient LLM Routing** | Async Gemini & HuggingFace Inference support with automatic fallback (`app/agent/llm.py`) and correlation headers (`X-Request-ID`, `X-Process-Time-Ms`). |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    C["Client (REST / SSE / WebSocket)"] --> API["FastAPI Service (app/main.py)"]
    API --> MW["Request ID & Error Handlers"]
    API --> LT["ExecutionTracker (app/lifecycle.py)"]
    API --> LG["LangGraph Agent (app/agent/graph.py)"]

    LG --> CL["classify node"]
    CL -->|tool intent| MT["mcp_tool node"]
    CL -->|general chat| CH["chat node"]

    MT --> MC["MCPClientManager (app/mcp/client.py)"]
    MC <-->|MCP v2 stdio| MS["MCPServer: ProductionTools (app/mcp/server.py)"]
    MS --> T["app/mcp/tools.py: calculator, current_time, knowledge_search, employee_lookup"]

    CH --> LLM["app/agent/llm.py (Gemini / HuggingFace / Fallback)"]
    MT --> FN["final node + InMemorySaver"]
    CH --> FN
```

---

## 📂 Project Structure

```text
L3-07/
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI app, lifespan MCP session, middleware, dashboard & API routes
│   ├── schemas.py               # Pydantic v2 request, response, lifecycle, and error schemas
│   ├── lifecycle.py             # ExecutionTracker for run audit logs and session conversation turns
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── graph.py             # Async LangGraph StateGraph workflow & routing logic
│   │   ├── state.py             # AgentState TypedDict shared across graph nodes
│   │   └── llm.py               # Async LLM provider integration (Gemini, HuggingFace, fallback)
│   └── mcp/
│       ├── __init__.py
│       ├── client.py            # Async MCPClientManager (ClientSession + stdio_client)
│       ├── server.py            # MCP v2 tool server ("ProductionTools")
│       └── tools.py             # Pure domain tool implementations (AST math, time, KB, directory)
├── docs/
│   ├── API_DOCS.md              # Detailed endpoint specification & JSON schemas
│   └── SAMPLE_CALLS.md          # Sample curl commands & captured live streaming outputs
├── examples/
│   └── sample_calls.py          # Runnable demo client for REST, SSE, WebSocket & lifecycle APIs
├── tests/
│   ├── __init__.py
│   └── test_api.py              # End-to-end pytest integration suite
├── Output/
│   └── Output.png               # Sample live dashboard & streaming output screenshot
├── main.py                      # Root ASGI entrypoint shim (re-exports app.main:app)
├── .env.example                 # Environment variable template
├── .gitignore                   # Git ignore rules (.env, caches, local databases)
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

---

## 🚀 Quick Start

### 1. Install Dependencies

Requires **Python 3.11+** (verified on Python 3.13).

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

Copy `.env.example` to `.env` and adjust settings as needed:

```bash
# Linux / macOS
cp .env.example .env

# Windows PowerShell
Copy-Item .env.example .env
```

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `auto` | `auto`, `gemini`, `huggingface`, or `mock` |
| `LLM_STRICT` | `false` | If `true`, raises `502` on upstream LLM errors instead of falling back |
| `GEMINI_API_KEY` | — | Optional Google Gemini API key |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model identifier |
| `HUGGINGFACE_API_KEY` | — | Optional HuggingFace Inference token |
| `MODEL_NAME` | `Qwen/Qwen2.5-7B-Instruct` | HuggingFace model repository ID |
| `LOG_LEVEL` | `INFO` | Application logging verbosity |
| `CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |

### 3. Start the API Server

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

> [!NOTE]
> On startup, FastAPI automatically spawns `python -m app.mcp.server` over `stdio`, performs the MCP handshake, and caches discovered tool schemas.
> If port `8000` is already occupied by another local project (e.g. on Windows, binding `0.0.0.0:8000` while another app holds `127.0.0.1:8000` causes `localhost:8000` to route to the other app), run on a dedicated port such as `--port 8001`.

Once running, open in your browser:
- **Interactive Dashboard & SSE Playground:** `http://127.0.0.1:8000/`
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`

---

## 🔌 API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive browser dashboard & live SSE playground |
| `GET` | `/health` | Service liveness, MCP connectivity, tool count, LLM mode & active runs |
| `GET` | `/tools` | Dynamically list tools registered on the connected MCP server |
| `POST` | `/agent/chat` | Synchronous LangGraph execution returning structured JSON |
| `POST` | `/agent/chat/stream` | **SSE (`text/event-stream`)** streaming execution |
| `WS` | `/agent/ws` | **WebSocket** bi-directional streaming execution |
| `GET` | `/agent/runs/{run_id}` | Full lifecycle audit (`events`, `tool_calls`, timings, errors) |
| `GET` | `/agent/runs` | List recent runs (filterable by `session_id`, `status`, `limit`) |
| `GET` | `/agent/sessions/{session_id}` | Retrieve conversation turns for a session |

### Streaming Events

Both `POST /agent/chat/stream` (SSE) and `WS /agent/ws` emit structured events in order:

```text
run_started ──► lifecycle (classify) ──► lifecycle (mcp_tool / chat) ──► tool_call ──► lifecycle (final) ──► token* ──► run_completed
                                                                                                                           └─► error (on failure)
```

---

## 🛠️ MCP Tool Server

[app/mcp/server.py](app/mcp/server.py) exposes four typed tools via `MCPServer("ProductionTools")`:

| Tool Name | Arguments | Description |
| :--- | :--- | :--- |
| `calculator` | `expression: str` | Safe AST-parsed arithmetic evaluator (`+`, `-`, `*`, `/`, `//`, `%`, `**`) — no `eval()` |
| `current_time` | `tz: str = "UTC"` | Returns current ISO-8601 timestamp for any valid IANA timezone |
| `knowledge_search` | `query: str` | Searches the internal knowledge base (`LangGraph`, `MCP`, `FastAPI`, `SSE`) |
| `employee_lookup` | `name: str` | Queries the sample employee directory (`Alice`, `Bob`, `Carol`) |

To run the MCP server standalone over `stdio`:

```bash
python -m app.mcp.server --transport stdio
```

---

## 💻 Example Calls

### Health Check & Synchronous Chat

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo-01", "message": "lookup Alice"}'
```

### Live SSE Streaming

```bash
curl -N -X POST http://localhost:8000/agent/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo-01", "message": "calculate (25 * 4) + 18"}'
```

### Python Sample Client

Run against a live server on port `8000`:

```bash
python examples/sample_calls.py
```

Or run self-contained in-process without starting `uvicorn`:

```bash
python examples/sample_calls.py --in-process
```

> [!TIP]
> See [docs/SAMPLE_CALLS.md](docs/SAMPLE_CALLS.md) for full captured SSE and WebSocket outputs, and [docs/API_DOCS.md](docs/API_DOCS.md) for complete schemas and error codes.

---

## 🧪 Testing

Run the end-to-end integration test suite (covering health, live MCP tool discovery, all agent routes, session memory, request validation, structured errors, SSE streaming, and WebSocket streaming):

```bash
python -m pytest -v
```
