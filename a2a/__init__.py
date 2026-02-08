"""A2A (Agent-to-Agent) Protocol Implementation — JSON-RPC 2.0."""

__all__ = ["A2AServer", "A2AClient", "models"]

def __getattr__(name):
    """Lazy import for A2A components."""
    if name == "A2AServer":
        from .server import A2AServer
        return A2AServer
    elif name == "A2AClient":
        from .client import A2AClient
        return A2AClient
    elif name == "models":
        from . import models
        return models
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
