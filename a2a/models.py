"""A2A Protocol Models — Google A2A spec-compliant Pydantic types.

Implements JSON-RPC 2.0 envelope, task lifecycle, typed messages,
artifacts, and agent cards per the A2A specification.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field
import uuid


# ---------------------------------------------------------------------------
# Task lifecycle
# ---------------------------------------------------------------------------

class TaskState(str, Enum):
    """A2A task lifecycle states."""
    SUBMITTED = "submitted"
    WORKING = "working"
    INPUT_REQUIRED = "input-required"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


# ---------------------------------------------------------------------------
# Message parts
# ---------------------------------------------------------------------------

class TextPart(BaseModel):
    """Plain-text message part."""
    type: str = "text"
    text: str


class FilePart(BaseModel):
    """File/binary message part."""
    type: str = "file"
    file: Dict[str, Any] = Field(
        default_factory=dict,
        description="File metadata: name, mimeType, bytes (base64) or uri",
    )


class DataPart(BaseModel):
    """Structured data message part (JSON payload)."""
    type: str = "data"
    data: Dict[str, Any] = Field(default_factory=dict)


Part = Union[TextPart, FilePart, DataPart]


# ---------------------------------------------------------------------------
# Message & Artifact
# ---------------------------------------------------------------------------

class Message(BaseModel):
    """A2A message exchanged between agents."""
    role: str = "user"
    parts: List[Part] = Field(default_factory=list)
    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))


class Artifact(BaseModel):
    """Structured output produced by an agent."""
    artifact_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    parts: List[Part] = Field(default_factory=list)
    name: Optional[str] = None
    description: Optional[str] = None


# ---------------------------------------------------------------------------
# Task status & task
# ---------------------------------------------------------------------------

class TaskStatus(BaseModel):
    """Current status of a task."""
    state: TaskState
    message: Optional[Message] = None
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class Task(BaseModel):
    """A2A task with full lifecycle."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    context_id: Optional[str] = None
    status: TaskStatus = Field(
        default_factory=lambda: TaskStatus(state=TaskState.SUBMITTED)
    )
    artifacts: List[Artifact] = Field(default_factory=list)
    history: List[Message] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Agent card
# ---------------------------------------------------------------------------

class AgentSkill(BaseModel):
    """A single skill an agent can perform."""
    id: str
    name: str
    description: str
    tags: List[str] = Field(default_factory=list)
    examples: List[str] = Field(default_factory=list)


class AgentCapabilities(BaseModel):
    """Declared agent capabilities."""
    streaming: bool = False
    push_notifications: bool = False
    state_transition_history: bool = False


class AgentCard(BaseModel):
    """Full A2A agent card (served at /.well-known/agent.json)."""
    name: str
    description: str
    url: str = ""
    version: str = "1.0.0"
    protocol_version: str = "0.3.0"
    skills: List[AgentSkill] = Field(default_factory=list)
    capabilities: AgentCapabilities = Field(default_factory=AgentCapabilities)
    default_input_modes: List[str] = Field(default_factory=lambda: ["application/json"])
    default_output_modes: List[str] = Field(default_factory=lambda: ["application/json"])


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 envelope
# ---------------------------------------------------------------------------

class JSONRPCRequest(BaseModel):
    """JSON-RPC 2.0 request."""
    jsonrpc: str = "2.0"
    id: Union[str, int]
    method: str
    params: Dict[str, Any] = Field(default_factory=dict)


class JSONRPCError(BaseModel):
    """JSON-RPC 2.0 error object."""
    code: int
    message: str
    data: Optional[Any] = None


class JSONRPCResponse(BaseModel):
    """JSON-RPC 2.0 response."""
    jsonrpc: str = "2.0"
    id: Union[str, int]
    result: Optional[Any] = None
    error: Optional[JSONRPCError] = None


# ---------------------------------------------------------------------------
# Standard A2A error codes
# ---------------------------------------------------------------------------

class A2AError:
    """Standard A2A error codes (used in JSONRPCError.code)."""
    PARSE_ERROR = -32700
    INVALID_REQUEST = -32600
    METHOD_NOT_FOUND = -32601
    INVALID_PARAMS = -32602
    INTERNAL_ERROR = -32603
    TASK_NOT_FOUND = -32001
    TASK_NOT_CANCELABLE = -32002
    UNSUPPORTED_OPERATION = -32003
