"""Pydantic request, response, lifecycle, and structured error schemas."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9._:-]+$")


class ErrorDetail(BaseModel):
    """Structured error payload returned for all API and execution failures."""

    code: str = Field(..., description="Machine-readable error code.", examples=["VALIDATION_ERROR"])
    message: str = Field(..., description="Human-readable summary of the error.")
    details: Any = Field(default=None, description="Optional structured validation or diagnostic details.")
    request_id: str | None = Field(default=None, description="Correlation ID for the HTTP request.")
    run_id: str | None = Field(default=None, description="Execution run ID if the failure occurred during a run.")
    timestamp: str = Field(..., description="UTC ISO-8601 timestamp when the error occurred.")


class ErrorResponse(BaseModel):
    """Standard error envelope returned on 4xx/5xx responses."""

    success: Literal[False] = False
    error: ErrorDetail


class AgentChatRequest(BaseModel):
    """Input payload to execute or stream the LangGraph agent."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "session_id": "user-session-001",
                "message": "calculate (25 * 4) + 18",
                "timezone": "UTC",
                "metadata": {"source": "api-client"},
            }
        }
    )

    session_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Conversation session identifier (alphanumeric, '.', '_', ':', '-').",
        examples=["user-session-001"],
    )
    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="User prompt or instruction for the LangGraph agent.",
        examples=["calculate (25 * 4) + 18"],
    )
    timezone: str = Field(
        default="UTC",
        min_length=1,
        max_length=64,
        description="Optional IANA timezone name used for time queries.",
        examples=["UTC", "Asia/Kolkata"],
    )
    metadata: dict[str, str] = Field(
        default_factory=dict,
        description="Optional string key-value metadata attached to the execution run.",
    )

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped or not _SESSION_ID_RE.match(stripped):
            raise ValueError("session_id must contain only letters, digits, '.', '_', ':', or '-'.")
        return stripped

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be blank or whitespace only.")
        return stripped

    @field_validator("metadata")
    @classmethod
    def validate_metadata(cls, value: dict[str, str]) -> dict[str, str]:
        if len(value) > 20:
            raise ValueError("metadata cannot contain more than 20 entries.")
        return value


class ToolInvocationRecord(BaseModel):
    """Telemetry for a single MCP tool invocation during an agent run."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: str
    is_error: bool = False
    duration_ms: float = 0.0


class LifecycleEvent(BaseModel):
    """Timestamped state transition inside an agent execution run."""

    step: str
    status: Literal["queued", "started", "completed", "failed"]
    timestamp: str
    detail: str | None = None


class ExecutionRun(BaseModel):
    """Full execution lifecycle record for a single agent run."""

    run_id: str
    request_id: str
    session_id: str
    status: Literal["queued", "running", "completed", "failed"]
    route: str | None = None
    message: str
    final_answer: str | None = None
    tool_calls: list[ToolInvocationRecord] = Field(default_factory=list)
    events: list[LifecycleEvent] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
    duration_ms: float | None = None
    error: ErrorDetail | None = None


class AgentChatResponse(BaseModel):
    """Synchronous REST response returned by POST /agent/chat."""

    success: Literal[True] = True
    run_id: str
    request_id: str
    session_id: str
    status: Literal["completed"] = "completed"
    route: str
    response: str
    tool_calls: list[ToolInvocationRecord] = Field(default_factory=list)
    duration_ms: float
    timestamp: str


class MCPToolInfo(BaseModel):
    """Schema description of an MCP tool discovered from the MCP server."""

    name: str
    description: str
    input_schema: dict[str, Any] = Field(default_factory=dict)


class ToolsListResponse(BaseModel):
    """Response payload for GET /tools."""

    success: Literal[True] = True
    server_name: str
    transport: str
    tools: list[MCPToolInfo]


class HealthResponse(BaseModel):
    """Service readiness and dependency health status."""

    status: Literal["healthy", "degraded"]
    service: str
    version: str
    mcp_connected: bool
    mcp_tools_count: int
    llm_mode: str
    active_runs: int
    total_runs: int
    uptime_seconds: float


class SessionTurn(BaseModel):
    """Single conversation turn stored for a session."""

    run_id: str
    user_message: str
    assistant_response: str
    route: str
    timestamp: str


class SessionHistoryResponse(BaseModel):
    """Response payload for GET /agent/sessions/{session_id}."""

    success: Literal[True] = True
    session_id: str
    turn_count: int
    turns: list[SessionTurn]


class RunListResponse(BaseModel):
    """Response payload for GET /agent/runs."""

    success: Literal[True] = True
    count: int
    runs: list[ExecutionRun]
