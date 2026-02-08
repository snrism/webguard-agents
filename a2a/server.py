"""A2A Protocol Server — JSON-RPC 2.0 + task lifecycle.

Endpoints:
  GET  /.well-known/agent.json  — A2A AgentCard
  POST /                        — JSON-RPC 2.0 dispatcher (message/send, tasks/get, tasks/cancel)
  POST /execute                 — Legacy backward-compatible endpoint
  GET  /health                  — Health check
"""

import logging
import uuid
from datetime import datetime
from typing import Any, Dict, Optional, TYPE_CHECKING

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .models import (
    AgentCard as A2AAgentCard,
    AgentSkill,
    AgentCapabilities,
    Task,
    TaskState,
    TaskStatus,
    Message,
    Artifact,
    DataPart,
    JSONRPCRequest,
    JSONRPCResponse,
    JSONRPCError,
    A2AError,
)

if TYPE_CHECKING:
    from agents.base_agent import BaseAgent
else:
    from agents.base_agent import BaseAgent, AgentResponse, AgentResponseStatus

logger = logging.getLogger(__name__)


# Backward-compatible request/response for /execute
class ExecuteRequest(BaseModel):
    task: Dict[str, Any]
    request_id: Optional[str] = None


class ExecuteResponse(BaseModel):
    status: str
    result: Any
    message: str
    metadata: Optional[Dict[str, Any]] = None
    agent_id: Optional[str] = None


class A2AServer:
    """A2A Protocol Server — JSON-RPC 2.0 + legacy /execute."""

    def __init__(self, agent: BaseAgent, host: str = "0.0.0.0", port: int = 8000):
        self.agent = agent
        self.host = host
        self.port = port
        self.app = FastAPI(title=f"{agent.agent_card.name} A2A Server")

        # In-memory task store (task_id -> Task)
        self._tasks: Dict[str, Task] = {}

        self._register_routes()

    # ------------------------------------------------------------------
    # Build the A2A AgentCard from internal AgentMeta
    # ------------------------------------------------------------------
    def _build_agent_card(self) -> A2AAgentCard:
        meta = self.agent.get_agent_card()
        skills = [
            AgentSkill(
                id=cap,
                name=cap.replace("_", " ").title(),
                description=cap.replace("_", " "),
            )
            for cap in (meta.capabilities or [])
        ]
        return A2AAgentCard(
            name=meta.name,
            description=meta.description,
            url=f"http://{self.host}:{self.port}",
            version=meta.version,
            skills=skills,
            capabilities=AgentCapabilities(),
        )

    # ------------------------------------------------------------------
    # Route registration
    # ------------------------------------------------------------------
    def _register_routes(self):

        @self.app.get("/.well-known/agent.json")
        async def get_agent_card():
            return self._build_agent_card().model_dump()

        @self.app.post("/")
        async def jsonrpc_dispatch(request: Request):
            """JSON-RPC 2.0 dispatcher."""
            try:
                body = await request.json()
            except Exception:
                return JSONResponse(
                    content=JSONRPCResponse(
                        id="null",
                        error=JSONRPCError(
                            code=A2AError.PARSE_ERROR,
                            message="Invalid JSON",
                        ),
                    ).model_dump(),
                    status_code=200,
                )

            rpc = JSONRPCRequest(**body)
            handler = {
                "message/send": self._handle_message_send,
                "tasks/get": self._handle_tasks_get,
                "tasks/cancel": self._handle_tasks_cancel,
            }.get(rpc.method)

            if handler is None:
                return JSONResponse(
                    content=JSONRPCResponse(
                        id=rpc.id,
                        error=JSONRPCError(
                            code=A2AError.METHOD_NOT_FOUND,
                            message=f"Unknown method: {rpc.method}",
                        ),
                    ).model_dump(),
                    status_code=200,
                )

            return await handler(rpc)

        # Legacy endpoint — backward compat
        @self.app.post("/execute")
        async def execute_legacy(request: ExecuteRequest):
            try:
                logger.info(
                    f"Received legacy /execute request: {request.request_id} "
                    f"for agent {self.agent.agent_card.agent_id}"
                )
                response = await self.agent.execute(request.task)
                return ExecuteResponse(
                    status=response.status.value,
                    result=response.result,
                    message=response.message,
                    metadata=response.metadata,
                    agent_id=response.agent_id,
                )
            except Exception as e:
                logger.error(f"Error executing agent task: {e}", exc_info=True)
                return JSONResponse(
                    content={"detail": f"Agent execution failed: {str(e)}"},
                    status_code=500,
                )

        @self.app.get("/health")
        async def health():
            return {"status": "healthy", "agent_id": self.agent.agent_card.agent_id}

    # ------------------------------------------------------------------
    # JSON-RPC method handlers
    # ------------------------------------------------------------------
    async def _handle_message_send(self, rpc: JSONRPCRequest) -> JSONResponse:
        """Handle message/send — create task, run agent, return completed task."""
        params = rpc.params
        message_data = params.get("message", {})

        # 1. Create task in SUBMITTED state
        task = Task(
            context_id=params.get("context_id"),
            metadata=params.get("metadata", {}),
        )
        # Save incoming message in history
        if message_data:
            msg = Message(
                role=message_data.get("role", "user"),
                parts=[DataPart(data=p.get("data", {})) if p.get("type") == "data" else DataPart(data=p) for p in message_data.get("parts", [])],
                message_id=message_data.get("message_id", str(uuid.uuid4())),
            )
            task.history.append(msg)

        self._tasks[task.id] = task

        # 2. Transition to WORKING
        task.status = TaskStatus(state=TaskState.WORKING)

        # 3. Extract payload from DataPart(s)
        payload: Dict[str, Any] = {}
        for part in (msg.parts if message_data else []):
            if isinstance(part, DataPart):
                payload.update(part.data)

        try:
            # 4. Call agent
            agent_response = await self.agent.execute(payload)

            # 5. Wrap result in Artifact
            artifact = Artifact(
                name="result",
                description="Agent execution result",
                parts=[DataPart(data=agent_response.to_dict())],
            )
            task.artifacts.append(artifact)

            # 6. Transition to COMPLETED
            task.status = TaskStatus(
                state=TaskState.COMPLETED,
                message=Message(
                    role="agent",
                    parts=[DataPart(data={"message": agent_response.message})],
                ),
            )
        except Exception as e:
            logger.error(f"Agent execution failed: {e}", exc_info=True)
            task.status = TaskStatus(
                state=TaskState.FAILED,
                message=Message(
                    role="agent",
                    parts=[DataPart(data={"error": str(e)})],
                ),
            )

        self._tasks[task.id] = task

        return JSONResponse(
            content=JSONRPCResponse(
                id=rpc.id,
                result=task.model_dump(),
            ).model_dump(),
            status_code=200,
        )

    async def _handle_tasks_get(self, rpc: JSONRPCRequest) -> JSONResponse:
        """Handle tasks/get — retrieve task by ID."""
        task_id = rpc.params.get("id")
        if not task_id or task_id not in self._tasks:
            return JSONResponse(
                content=JSONRPCResponse(
                    id=rpc.id,
                    error=JSONRPCError(
                        code=A2AError.TASK_NOT_FOUND,
                        message=f"Task not found: {task_id}",
                    ),
                ).model_dump(),
                status_code=200,
            )
        return JSONResponse(
            content=JSONRPCResponse(
                id=rpc.id,
                result=self._tasks[task_id].model_dump(),
            ).model_dump(),
            status_code=200,
        )

    async def _handle_tasks_cancel(self, rpc: JSONRPCRequest) -> JSONResponse:
        """Handle tasks/cancel."""
        task_id = rpc.params.get("id")
        if not task_id or task_id not in self._tasks:
            return JSONResponse(
                content=JSONRPCResponse(
                    id=rpc.id,
                    error=JSONRPCError(
                        code=A2AError.TASK_NOT_FOUND,
                        message=f"Task not found: {task_id}",
                    ),
                ).model_dump(),
                status_code=200,
            )

        task = self._tasks[task_id]
        if task.status.state in (TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELED):
            return JSONResponse(
                content=JSONRPCResponse(
                    id=rpc.id,
                    error=JSONRPCError(
                        code=A2AError.TASK_NOT_CANCELABLE,
                        message=f"Task {task_id} is already in terminal state: {task.status.state.value}",
                    ),
                ).model_dump(),
                status_code=200,
            )

        task.status = TaskStatus(state=TaskState.CANCELED)
        self._tasks[task_id] = task

        return JSONResponse(
            content=JSONRPCResponse(
                id=rpc.id,
                result=task.model_dump(),
            ).model_dump(),
            status_code=200,
        )

    # ------------------------------------------------------------------
    # Server lifecycle
    # ------------------------------------------------------------------
    async def start(self):
        import uvicorn
        config = uvicorn.Config(
            self.app, host=self.host, port=self.port, log_level="info"
        )
        server = uvicorn.Server(config)
        await server.serve()

    def run(self):
        import uvicorn
        uvicorn.run(self.app, host=self.host, port=self.port)
