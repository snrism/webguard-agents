"""Lightweight distributed tracing using contextvars.

Provides trace/span context that works with asyncio and propagates
automatically across async calls. IDs are OpenTelemetry-compatible
hex format.
"""

import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Optional


def _hex_id() -> str:
    """Generate an OpenTelemetry-compatible hex ID (32 hex chars)."""
    return uuid.uuid4().hex


@dataclass
class TraceContext:
    """Immutable trace/span context."""
    trace_id: str = field(default_factory=_hex_id)
    span_id: str = field(default_factory=_hex_id)
    parent_span_id: Optional[str] = None


# Module-level context var — works with asyncio tasks automatically
_current_trace: ContextVar[Optional[TraceContext]] = ContextVar(
    "webguard_trace", default=None
)


def start_trace() -> TraceContext:
    """Start a new top-level trace and set it as current."""
    ctx = TraceContext()
    _current_trace.set(ctx)
    return ctx


def start_span(parent: Optional[TraceContext] = None) -> TraceContext:
    """Start a child span within the current (or given) trace."""
    parent = parent or _current_trace.get()
    if parent is None:
        return start_trace()
    ctx = TraceContext(
        trace_id=parent.trace_id,
        span_id=_hex_id(),
        parent_span_id=parent.span_id,
    )
    _current_trace.set(ctx)
    return ctx


def get_current_trace() -> Optional[TraceContext]:
    """Return the active TraceContext, or None if no trace is active."""
    return _current_trace.get()
