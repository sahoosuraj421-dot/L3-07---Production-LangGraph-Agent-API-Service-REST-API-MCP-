"""Production FastAPI service exposing a LangGraph agent backed by MCP tools."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Path as ApiPath, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.agent.graph import build_agent_graph
from app.agent.llm import LLMProviderError, get_llm_mode, stream_text_chunks
from app.lifecycle import ExecutionTracker, utc_now_iso
from app.mcp.client import MCPClientError, MCPClientManager
from app.schemas import (
    AgentChatRequest,
    AgentChatResponse,
    ErrorDetail,
    ErrorResponse,
    ExecutionRun,
    HealthResponse,
    RunListResponse,
    SessionHistoryResponse,
    ToolInvocationRecord,
    ToolsListResponse,
)

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("agent_api")

SERVICE_NAME = "Production LangGraph Agent API"
SERVICE_VERSION = "1.0.0"

mcp_client = MCPClientManager()
tracker = ExecutionTracker()
agent_graph = build_agent_graph(mcp_client)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize MCP tool server connection on startup and close it on shutdown."""
    try:
        await mcp_client.connect()
    except MCPClientError as exc:
        logger.error("MCP startup connection failed: %s (%s)", exc.message, exc.details)
    yield
    await mcp_client.close()


app = FastAPI(
    title=SERVICE_NAME,
    version=SERVICE_VERSION,
    description=(
        "Production REST & Streaming API service wrapping a stateful LangGraph agent "
        "backed by Model Context Protocol (MCP) tool servers."
    ),
    lifespan=lifespan,
    responses={
        422: {"model": ErrorResponse, "description": "Validation Error"},
        500: {"model": ErrorResponse, "description": "Internal Server Error"},
        502: {"model": ErrorResponse, "description": "Upstream Dependency Error"},
    },
)

cors_origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "*").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_request_id(request: Request) -> str:
    return getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:12]}")


def _error_response(
    status_code: int,
    code: str,
    message: str,
    details: Any = None,
    request_id: str | None = None,
    run_id: str | None = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            details=jsonable_encoder(details) if details is not None else None,
            request_id=request_id,
            run_id=run_id,
            timestamp=utc_now_iso(),
        )
    )
    headers = {"X-Request-ID": request_id} if request_id else None
    return JSONResponse(status_code=status_code, content=jsonable_encoder(payload), headers=headers)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
    request.state.request_id = request_id
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = str(duration_ms)
    logger.info(
        "%s %s -> %s (%.2f ms) [request_id=%s]",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
        request_id,
    )
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return _error_response(
        status_code=422,
        code="VALIDATION_ERROR",
        message="Request validation failed.",
        details=exc.errors(),
        request_id=_get_request_id(request),
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    detail = exc.detail
    if isinstance(detail, dict) and "code" in detail and "message" in detail:
        return _error_response(
            status_code=exc.status_code,
            code=detail["code"],
            message=detail["message"],
            details=detail.get("details"),
            request_id=_get_request_id(request),
            run_id=detail.get("run_id"),
        )
    return _error_response(
        status_code=exc.status_code,
        code="HTTP_ERROR",
        message=str(detail),
        request_id=_get_request_id(request),
    )


@app.exception_handler(MCPClientError)
async def mcp_exception_handler(request: Request, exc: MCPClientError) -> JSONResponse:
    status_map = {
        "MCP_TOOL_ERROR": 422,
        "MCP_TOOL_TIMEOUT": 504,
        "MCP_SERVER_NOT_FOUND": 503,
        "MCP_CONNECTION_FAILED": 503,
    }
    return _error_response(
        status_code=status_map.get(exc.code, 502),
        code=exc.code,
        message=exc.message,
        details=exc.details,
        request_id=_get_request_id(request),
    )


@app.exception_handler(LLMProviderError)
async def llm_exception_handler(request: Request, exc: LLMProviderError) -> JSONResponse:
    return _error_response(
        status_code=502,
        code=exc.code,
        message=exc.message,
        details=exc.details,
        request_id=_get_request_id(request),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error [request_id=%s]: %s", _get_request_id(request), exc)
    return _error_response(
        status_code=500,
        code="INTERNAL_SERVER_ERROR",
        message="An unexpected internal error occurred.",
        request_id=_get_request_id(request),
    )


def _format_sse(event_name: str, data: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _build_graph_input(req: AgentChatRequest, run_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    input_state: dict[str, Any] = {
        "run_id": run_id,
        "session_id": req.session_id,
        "user_message": req.message,
        "timezone": req.timezone,
        "route": "",
        "tool_name": "",
        "tool_args": {},
        "tool_result": "",
        "tool_calls": [],
        "final_answer": "",
        "events": [],
    }
    config = {"configurable": {"thread_id": req.session_id}}
    return input_state, config


async def _execute_agent_events(
    req: AgentChatRequest,
    request_id: str,
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Execute the LangGraph agent and yield structured lifecycle + streaming events."""
    run = await tracker.create_run(
        request_id=request_id,
        session_id=req.session_id,
        message=req.message,
        metadata=req.metadata,
    )
    run_id = run.run_id
    await tracker.mark_running(run_id)

    yield (
        "run_started",
        {
            "run_id": run_id,
            "request_id": request_id,
            "session_id": req.session_id,
            "status": "running",
            "timestamp": utc_now_iso(),
        },
    )

    input_state, config = _build_graph_input(req, run_id)
    route = "chat"
    final_answer = ""
    recorded_tool_calls: list[ToolInvocationRecord] = []
    finished = False

    try:
        async for chunk in agent_graph.astream(input_state, config=config, stream_mode="updates"):
            for node_name, node_output in chunk.items():
                if not isinstance(node_output, dict):
                    continue

                if node_name == "classify":
                    route = node_output.get("route", "chat")
                    await tracker.set_route(run_id, route)
                    detail = f"Route selected: '{route}'"
                    if node_output.get("tool_name"):
                        detail += f" (MCP tool: '{node_output['tool_name']}')"
                    ev = await tracker.add_event(run_id, "classify", "completed", detail)
                    yield ("lifecycle", {"run_id": run_id, **ev.model_dump()})

                elif node_name == "mcp_tool":
                    for raw_tc in node_output.get("tool_calls") or []:
                        record = ToolInvocationRecord.model_validate(raw_tc)
                        recorded_tool_calls.append(record)
                        await tracker.add_tool_call(run_id, record)
                        ev = await tracker.add_event(
                            run_id,
                            f"mcp_tool:{record.tool_name}",
                            "completed",
                            f"Executed MCP tool '{record.tool_name}' in {record.duration_ms} ms.",
                        )
                        yield ("lifecycle", {"run_id": run_id, **ev.model_dump()})
                        yield ("tool_call", {"run_id": run_id, **record.model_dump()})

                elif node_name == "chat":
                    ev = await tracker.add_event(
                        run_id,
                        "chat",
                        "completed",
                        "Generated conversational LLM response.",
                    )
                    yield ("lifecycle", {"run_id": run_id, **ev.model_dump()})

                elif node_name == "final":
                    final_answer = node_output.get("final_answer", "")
                    ev = await tracker.add_event(run_id, "final", "completed", "Final response assembled.")
                    yield ("lifecycle", {"run_id": run_id, **ev.model_dump()})

        token_index = 0
        async for piece in stream_text_chunks(final_answer):
            yield (
                "token",
                {
                    "run_id": run_id,
                    "index": token_index,
                    "content": piece,
                },
            )
            token_index += 1
            await asyncio.sleep(0.01)

        completed_run = await tracker.mark_completed(run_id, final_answer=final_answer, route=route)
        finished = True
        yield (
            "run_completed",
            {
                "run_id": run_id,
                "request_id": request_id,
                "session_id": req.session_id,
                "status": "completed",
                "route": route,
                "response": final_answer,
                "tool_calls": [tc.model_dump() for tc in recorded_tool_calls],
                "duration_ms": completed_run.duration_ms,
                "timestamp": completed_run.completed_at,
            },
        )
    except MCPClientError as exc:
        err = ErrorDetail(
            code=exc.code,
            message=exc.message,
            details=exc.details,
            request_id=request_id,
            run_id=run_id,
            timestamp=utc_now_iso(),
        )
        await tracker.mark_failed(run_id, err)
        finished = True
        yield ("error", err.model_dump())
    except LLMProviderError as exc:
        err = ErrorDetail(
            code=exc.code,
            message=exc.message,
            details=exc.details,
            request_id=request_id,
            run_id=run_id,
            timestamp=utc_now_iso(),
        )
        await tracker.mark_failed(run_id, err)
        finished = True
        yield ("error", err.model_dump())
    except Exception as exc:
        logger.exception("Streaming execution failed [run_id=%s]: %s", run_id, exc)
        err = ErrorDetail(
            code="EXECUTION_FAILED",
            message="Agent execution failed unexpectedly.",
            details=str(exc),
            request_id=request_id,
            run_id=run_id,
            timestamp=utc_now_iso(),
        )
        await tracker.mark_failed(run_id, err)
        finished = True
        yield ("error", err.model_dump())
    finally:
        if not finished:
            await tracker.mark_failed(
                run_id,
                ErrorDetail(
                    code="STREAM_ABORTED",
                    message="Streaming client disconnected before completion.",
                    request_id=request_id,
                    run_id=run_id,
                    timestamp=utc_now_iso(),
                ),
            )


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Production LangGraph Agent API (REST + MCP)</title>
  <style>
    :root { color-scheme: dark; --bg: #0b1020; --card: #131a2e; --border: #253052; --text: #e6ecff; --muted: #93a1c6; --accent: #4f8cff; --ok: #22c55e; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
    .wrap { max-width: 960px; margin: 0 auto; padding: 28px 20px 48px; }
    header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 24px; }
    h1 { margin: 0; font-size: 1.5rem; }
    .links a { color: var(--accent); text-decoration: none; margin-left: 14px; font-size: 0.92rem; }
    .links a:hover { text-decoration: underline; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 20px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
    .label { color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }
    .value { font-size: 1.15rem; font-weight: 600; margin-top: 4px; }
    .ok { color: var(--ok); }
    .row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }
    input, button { font: inherit; border-radius: 8px; border: 1px solid var(--border); padding: 10px 12px; }
    input { background: #0d1326; color: var(--text); flex: 1; min-width: 180px; }
    button { background: var(--accent); color: #fff; border: none; cursor: pointer; font-weight: 600; }
    button.secondary { background: #1e2947; }
    pre { background: #090d1a; border: 1px solid var(--border); border-radius: 8px; padding: 12px; overflow: auto; max-height: 320px; font-size: 0.85rem; white-space: pre-wrap; }
    .pill { display: inline-block; background: #1d2848; border: 1px solid var(--border); padding: 2px 8px; border-radius: 999px; font-size: 0.8rem; margin: 2px 4px 2px 0; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Production LangGraph Agent API</h1>
        <div style="color: var(--muted); font-size: 0.9rem;">REST + SSE + WebSocket backed by MCP Tool Server</div>
      </div>
      <nav class="links">
        <a href="/docs">Swagger UI</a>
        <a href="/redoc">ReDoc</a>
        <a href="/health">Health JSON</a>
        <a href="/tools">MCP Tools</a>
        <a href="/agent/runs">Runs</a>
      </nav>
    </header>

    <div class="grid">
      <div class="card"><div class="label">Service Status</div><div id="status" class="value">Loading...</div></div>
      <div class="card"><div class="label">MCP Tools</div><div id="toolsCount" class="value">-</div></div>
      <div class="card"><div class="label">LLM Mode</div><div id="llmMode" class="value">-</div></div>
      <div class="card"><div class="label">Total Runs</div><div id="totalRuns" class="value">-</div></div>
    </div>

    <div class="card" style="margin-bottom: 20px;">
      <div class="label" style="margin-bottom: 8px;">Discovered MCP Tools</div>
      <div id="toolsList">Loading...</div>
    </div>

    <div class="card">
      <div class="label" style="margin-bottom: 10px;">Live Agent Playground (SSE Streaming)</div>
      <div class="row">
        <input id="sessionId" value="browser-demo-01" placeholder="session_id" style="max-width: 210px;" />
        <input id="message" value="calculate (25 * 4) + 18" placeholder="Ask anything, e.g. lookup Alice, what time is it, explain langgraph" />
        <button onclick="runStream()">Stream (SSE)</button>
        <button class="secondary" onclick="runSync()">Send (REST)</button>
      </div>
      <div class="label" style="margin-top: 10px;">Agent Output</div>
      <pre id="answer">(Ready)</pre>
      <div class="label" style="margin-top: 10px;">Stream &amp; Lifecycle Events</div>
      <pre id="events">[]</pre>
    </div>
  </div>
  <script>
    async function refreshMeta() {
      const [h, t] = await Promise.all([fetch('/health').then(r => r.json()), fetch('/tools').then(r => r.json())]);
      const st = document.getElementById('status');
      st.textContent = h.status.toUpperCase();
      st.className = 'value ' + (h.status === 'healthy' ? 'ok' : '');
      document.getElementById('toolsCount').textContent = h.mcp_tools_count + (h.mcp_connected ? ' (connected)' : ' (offline)');
      document.getElementById('llmMode').textContent = h.llm_mode;
      document.getElementById('totalRuns').textContent = h.total_runs;
      const listEl = document.getElementById('toolsList');
      listEl.replaceChildren();
      for (const x of (t.tools || [])) {
        const span = document.createElement('span');
        span.className = 'pill';
        span.title = x.description || '';
        span.textContent = x.name;
        listEl.appendChild(span);
      }
    }
    async function runSync() {
      const answerEl = document.getElementById('answer');
      const eventsEl = document.getElementById('events');
      answerEl.textContent = 'Running...';
      const resp = await fetch('/agent/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: document.getElementById('sessionId').value, message: document.getElementById('message').value })
      });
      const data = await resp.json();
      answerEl.textContent = data.response || JSON.stringify(data, null, 2);
      eventsEl.textContent = JSON.stringify(data, null, 2);
      refreshMeta();
    }
    async function runStream() {
      const answerEl = document.getElementById('answer');
      const eventsEl = document.getElementById('events');
      answerEl.textContent = '';
      eventsEl.textContent = '';
      const resp = await fetch('/agent/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: document.getElementById('sessionId').value, message: document.getElementById('message').value })
      });
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split('\\n\\n');
        buffer = parts.pop() || '';
        for (const block of parts) {
          if (!block.trim()) continue;
          eventsEl.textContent += block + '\\n\\n';
          const evLine = block.split('\\n').find(l => l.startsWith('event:'));
          const dataLine = block.split('\\n').find(l => l.startsWith('data:'));
          if (evLine && dataLine) {
            const evName = evLine.slice(6).trim();
            const payload = JSON.parse(dataLine.slice(5).trim());
            if (evName === 'token') answerEl.textContent += payload.content;
            if (evName === 'error') answerEl.textContent = JSON.stringify(payload, null, 2);
          }
        }
      }
      refreshMeta();
    }
    refreshMeta();
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def dashboard() -> HTMLResponse:
    """Serve an interactive browser dashboard and SSE playground at the root URL."""
    return HTMLResponse(content=_DASHBOARD_HTML)


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
async def health() -> HealthResponse:
    """Return service liveness, MCP server connectivity, LLM mode, and run metrics."""
    runtime_stats = await tracker.stats()
    tools_count = len(mcp_client.cached_tools)
    status = "healthy" if mcp_client.is_connected else "degraded"
    return HealthResponse(
        status=status,
        service=SERVICE_NAME,
        version=SERVICE_VERSION,
        mcp_connected=mcp_client.is_connected,
        mcp_tools_count=tools_count,
        llm_mode=get_llm_mode(),
        active_runs=int(runtime_stats["active_runs"]),
        total_runs=int(runtime_stats["total_runs"]),
        uptime_seconds=float(runtime_stats["uptime_seconds"]),
    )


@app.get("/tools", response_model=ToolsListResponse, tags=["MCP Tools"])
async def list_mcp_tools(
    refresh: bool = Query(default=False, description="Force fresh tool discovery from the MCP server."),
) -> ToolsListResponse:
    """List all tools dynamically discovered from the connected MCP tool server."""
    tools = await mcp_client.list_tools(refresh=refresh)
    return ToolsListResponse(
        server_name=mcp_client.server_name,
        transport=mcp_client.transport,
        tools=tools,
    )


@app.post("/agent/chat", response_model=AgentChatResponse, tags=["Agent Execution"])
async def agent_chat(req: AgentChatRequest, request: Request) -> AgentChatResponse:
    """Execute the LangGraph agent synchronously and return the final structured response."""
    request_id = _get_request_id(request)
    run = await tracker.create_run(
        request_id=request_id,
        session_id=req.session_id,
        message=req.message,
        metadata=req.metadata,
    )
    run_id = run.run_id
    await tracker.mark_running(run_id)

    input_state, config = _build_graph_input(req, run_id)
    try:
        result = await agent_graph.ainvoke(input_state, config=config)
        route = result.get("route", "chat")
        await tracker.set_route(run_id, route)

        tool_records: list[ToolInvocationRecord] = []
        for raw_tc in result.get("tool_calls") or []:
            record = ToolInvocationRecord.model_validate(raw_tc)
            tool_records.append(record)
            await tracker.add_tool_call(run_id, record)

        for ev in result.get("events") or []:
            await tracker.add_event(
                run_id,
                step=ev.get("step", "node"),
                status=ev.get("status", "completed"),
                detail=ev.get("detail"),
            )

        final_answer = result.get("final_answer", "")
        completed_run = await tracker.mark_completed(run_id, final_answer=final_answer, route=route)
        return AgentChatResponse(
            run_id=run_id,
            request_id=request_id,
            session_id=req.session_id,
            route=route,
            response=final_answer,
            tool_calls=tool_records,
            duration_ms=completed_run.duration_ms or 0.0,
            timestamp=completed_run.completed_at or utc_now_iso(),
        )
    except MCPClientError as exc:
        err = ErrorDetail(
            code=exc.code,
            message=exc.message,
            details=exc.details,
            request_id=request_id,
            run_id=run_id,
            timestamp=utc_now_iso(),
        )
        await tracker.mark_failed(run_id, err)
        raise
    except LLMProviderError as exc:
        err = ErrorDetail(
            code=exc.code,
            message=exc.message,
            details=exc.details,
            request_id=request_id,
            run_id=run_id,
            timestamp=utc_now_iso(),
        )
        await tracker.mark_failed(run_id, err)
        raise
    except Exception as exc:
        err = ErrorDetail(
            code="EXECUTION_FAILED",
            message="Agent execution failed unexpectedly.",
            details=str(exc),
            request_id=request_id,
            run_id=run_id,
            timestamp=utc_now_iso(),
        )
        await tracker.mark_failed(run_id, err)
        raise


@app.post("/agent/chat/stream", tags=["Agent Execution"])
async def agent_chat_stream(req: AgentChatRequest, request: Request) -> StreamingResponse:
    """Stream agent lifecycle events, MCP tool calls, and output tokens over Server-Sent Events (SSE)."""
    request_id = _get_request_id(request)

    async def event_generator() -> AsyncIterator[str]:
        async for event_name, payload in _execute_agent_events(req, request_id):
            if await request.is_disconnected():
                logger.info("SSE client disconnected [request_id=%s]", request_id)
                break
            yield _format_sse(event_name, payload)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.websocket("/agent/ws")
async def agent_websocket(websocket: WebSocket) -> None:
    """Stream LangGraph agent execution and MCP tool events over WebSocket."""
    await websocket.accept()
    try:
        while True:
            raw_text = await websocket.receive_text()
            request_id = f"ws_{uuid.uuid4().hex[:12]}"
            try:
                payload = json.loads(raw_text)
                req = AgentChatRequest.model_validate(payload)
            except (json.JSONDecodeError, ValidationError) as exc:
                details = jsonable_encoder(exc.errors()) if isinstance(exc, ValidationError) else str(exc)
                err = ErrorDetail(
                    code="VALIDATION_ERROR",
                    message="Invalid WebSocket request payload.",
                    details=details,
                    request_id=request_id,
                    timestamp=utc_now_iso(),
                )
                await websocket.send_json({"event": "error", "data": jsonable_encoder(err)})
                continue

            async for event_name, data in _execute_agent_events(req, request_id):
                await websocket.send_json({"event": event_name, "data": data})
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")


@app.get("/agent/runs/{run_id}", response_model=ExecutionRun, tags=["Lifecycle Tracking"])
async def get_run(
    run_id: str = ApiPath(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$"),
) -> ExecutionRun:
    """Retrieve the full execution lifecycle record for a specific run_id."""
    run = await tracker.get_run(run_id)
    if run is None:
        raise StarletteHTTPException(
            status_code=404,
            detail={
                "code": "RUN_NOT_FOUND",
                "message": f"Execution run '{run_id}' was not found.",
            },
        )
    return run


@app.get("/agent/runs", response_model=RunListResponse, tags=["Lifecycle Tracking"])
async def list_runs(
    session_id: str | None = Query(default=None, description="Filter runs by session_id."),
    status: Literal["queued", "running", "completed", "failed"] | None = Query(
        default=None,
        description="Filter runs by status (queued, running, completed, failed).",
    ),
    limit: int = Query(default=50, ge=1, le=200, description="Maximum number of runs to return."),
) -> RunListResponse:
    """List recent agent execution runs with optional filtering."""
    runs = await tracker.list_runs(session_id=session_id, status=status, limit=limit)
    return RunListResponse(count=len(runs), runs=runs)


@app.get("/agent/sessions/{session_id}", response_model=SessionHistoryResponse, tags=["Lifecycle Tracking"])
async def get_session_history(
    session_id: str = ApiPath(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9._:-]+$"),
) -> SessionHistoryResponse:
    """Retrieve recorded conversation turns for a given session_id."""
    turns = await tracker.get_session_turns(session_id)
    return SessionHistoryResponse(
        session_id=session_id,
        turn_count=len(turns),
        turns=turns,
    )
