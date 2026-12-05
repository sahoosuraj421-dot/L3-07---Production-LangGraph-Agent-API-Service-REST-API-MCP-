"""Execution lifecycle tracking and session history store."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone

from app.schemas import (
    ErrorDetail,
    ExecutionRun,
    LifecycleEvent,
    SessionTurn,
    ToolInvocationRecord,
)


def utc_now_iso() -> str:
    """Return current UTC time in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class ExecutionTracker:
    """In-memory execution lifecycle tracker and session turn store."""

    def __init__(self, max_runs: int = 1000) -> None:
        self._runs: dict[str, ExecutionRun] = {}
        self._run_order: list[str] = []
        self._run_start_perf: dict[str, float] = {}
        self._sessions: dict[str, list[SessionTurn]] = defaultdict(list)
        self._max_runs = max_runs
        self._started_perf = time.perf_counter()
        self._lock = asyncio.Lock()

    async def create_run(
        self,
        request_id: str,
        session_id: str,
        message: str,
        metadata: dict[str, str] | None = None,
    ) -> ExecutionRun:
        """Create and register a new run in 'queued' state."""
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        run = ExecutionRun(
            run_id=run_id,
            request_id=request_id,
            session_id=session_id,
            status="queued",
            message=message,
            metadata=dict(metadata or {}),
            created_at=now,
            events=[
                LifecycleEvent(
                    step="request_received",
                    status="queued",
                    timestamp=now,
                    detail="Execution queued for LangGraph agent.",
                )
            ],
        )
        async with self._lock:
            self._runs[run_id] = run
            self._run_order.append(run_id)
            if len(self._run_order) > self._max_runs:
                evicted_id = self._run_order.pop(0)
                self._runs.pop(evicted_id, None)
                self._run_start_perf.pop(evicted_id, None)
        return run.model_copy(deep=True)

    async def mark_running(self, run_id: str) -> ExecutionRun:
        """Transition a run from queued to running."""
        now = utc_now_iso()
        async with self._lock:
            run = self._runs[run_id]
            run.status = "running"
            run.started_at = now
            self._run_start_perf[run_id] = time.perf_counter()
            run.events.append(
                LifecycleEvent(
                    step="agent_execution",
                    status="started",
                    timestamp=now,
                    detail="LangGraph execution started.",
                )
            )
            return run.model_copy(deep=True)

    async def add_event(
        self,
        run_id: str,
        step: str,
        status: str,
        detail: str | None = None,
    ) -> LifecycleEvent:
        """Append a lifecycle event to a run."""
        event = LifecycleEvent(
            step=step,
            status=status,  # type: ignore[arg-type]
            timestamp=utc_now_iso(),
            detail=detail,
        )
        async with self._lock:
            run = self._runs[run_id]
            run.events.append(event)
        return event

    async def set_route(self, run_id: str, route: str) -> None:
        """Record the classified route on the run."""
        async with self._lock:
            self._runs[run_id].route = route

    async def add_tool_call(self, run_id: str, record: ToolInvocationRecord) -> None:
        """Record an MCP tool call on the run."""
        async with self._lock:
            self._runs[run_id].tool_calls.append(record)

    async def mark_completed(self, run_id: str, final_answer: str, route: str) -> ExecutionRun:
        """Mark a run as completed and record its session turn."""
        now = utc_now_iso()
        async with self._lock:
            run = self._runs[run_id]
            start_perf = self._run_start_perf.pop(run_id, None)
            duration_ms = round((time.perf_counter() - start_perf) * 1000, 2) if start_perf else 0.0
            run.status = "completed"
            run.route = route
            run.final_answer = final_answer
            run.completed_at = now
            run.duration_ms = duration_ms
            run.events.append(
                LifecycleEvent(
                    step="agent_execution",
                    status="completed",
                    timestamp=now,
                    detail=f"Completed in {duration_ms} ms.",
                )
            )
            self._sessions[run.session_id].append(
                SessionTurn(
                    run_id=run_id,
                    user_message=run.message,
                    assistant_response=final_answer,
                    route=route,
                    timestamp=now,
                )
            )
            return run.model_copy(deep=True)

    async def mark_failed(self, run_id: str, error: ErrorDetail) -> ExecutionRun:
        """Mark a run as failed with structured error metadata."""
        now = utc_now_iso()
        async with self._lock:
            run = self._runs[run_id]
            start_perf = self._run_start_perf.pop(run_id, None)
            duration_ms = round((time.perf_counter() - start_perf) * 1000, 2) if start_perf else 0.0
            run.status = "failed"
            run.completed_at = now
            run.duration_ms = duration_ms
            run.error = error
            run.events.append(
                LifecycleEvent(
                    step="agent_execution",
                    status="failed",
                    timestamp=now,
                    detail=f"{error.code}: {error.message}",
                )
            )
            return run.model_copy(deep=True)

    async def get_run(self, run_id: str) -> ExecutionRun | None:
        """Fetch a single execution run by ID."""
        async with self._lock:
            run = self._runs.get(run_id)
            return run.model_copy(deep=True) if run else None

    async def list_runs(
        self,
        session_id: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[ExecutionRun]:
        """List recent execution runs, optionally filtered by session_id or status."""
        async with self._lock:
            items: list[ExecutionRun] = []
            for run_id in reversed(self._run_order):
                run = self._runs.get(run_id)
                if run is None:
                    continue
                if session_id and run.session_id != session_id:
                    continue
                if status and run.status != status:
                    continue
                items.append(run.model_copy(deep=True))
                if len(items) >= limit:
                    break
            return items

    async def get_session_turns(self, session_id: str) -> list[SessionTurn]:
        """Return all recorded conversation turns for a session."""
        async with self._lock:
            return [turn.model_copy(deep=True) for turn in self._sessions.get(session_id, [])]

    async def stats(self) -> dict[str, int | float]:
        """Return runtime statistics for health reporting."""
        async with self._lock:
            active = sum(1 for r in self._runs.values() if r.status in ("queued", "running"))
            return {
                "active_runs": active,
                "total_runs": len(self._runs),
                "uptime_seconds": round(time.perf_counter() - self._started_perf, 2),
            }
