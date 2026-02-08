"""Base agent class following ADK patterns with A2A support."""

import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from enum import Enum

from utils.a2a_logger import get_a2a_logger
from utils.agent_logger import AgentLogger
from utils.tracing import start_span, get_current_trace


class AgentResponseStatus(Enum):
    """Status of agent response."""
    SUCCESS = "success"
    ERROR = "error"


@dataclass
class AgentMeta:
    """Agent metadata (internal dataclass — not the A2A AgentCard)."""
    name: str
    description: str
    capabilities: List[str]
    version: str = "1.0.0"
    agent_id: Optional[str] = None


@dataclass
class AgentResponse:
    """Standardized agent response format."""
    status: AgentResponseStatus
    result: Any
    message: str
    metadata: Optional[Dict[str, Any]] = None
    agent_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dict (for A2A transport)."""
        return {
            "status": self.status.value,
            "result": self.result,
            "message": self.message,
            "metadata": self.metadata,
            "agent_id": self.agent_id,
        }


class BaseAgent(ABC):
    """Base agent class following ADK patterns with A2A protocol support."""

    def __init__(
        self,
        agent_card: AgentMeta,
        sub_agents: Optional[List['BaseAgent']] = None,
        enable_a2a: bool = False,
        agent_url: Optional[str] = None
    ):
        self.agent_card = agent_card
        self.agent_card.agent_id = agent_card.agent_id or f"{agent_card.name.lower().replace(' ', '_')}"
        self.sub_agents = sub_agents or []
        self.enable_a2a = enable_a2a
        self.agent_url = agent_url

        # Initialize logging
        self.agent_logger = AgentLogger(self.agent_card.agent_id)
        self.a2a_logger = get_a2a_logger()

    @abstractmethod
    async def execute(self, task: Dict[str, Any]) -> AgentResponse:
        pass

    def get_agent_card(self) -> AgentMeta:
        return self.agent_card

    def add_sub_agent(self, agent: 'BaseAgent'):
        self.sub_agents.append(agent)
        self.agent_logger.log_agent_action(
            "sub_agent_added",
            {"sub_agent": agent.agent_card.agent_id}
        )

    async def _call_sub_agent(
        self,
        sub_agent: 'BaseAgent',
        task: Dict[str, Any],
        request_id: Optional[str] = None
    ) -> 'AgentResponse':
        """Call a sub-agent with A2A protocol support and tracing."""
        request_id = request_id or str(uuid.uuid4())

        # Start a child span for this sub-agent call
        span = start_span()

        # Determine if we should use A2A protocol
        use_a2a = (
            (self.enable_a2a or sub_agent.enable_a2a) and
            hasattr(sub_agent, 'agent_url') and
            sub_agent.agent_url
        )
        protocol = "a2a_http" if use_a2a else "local"

        start_time = time.time()

        # Log request
        self.agent_logger.log_sub_agent_call(
            sub_agent.agent_card.agent_id,
            task,
            protocol
        )
        self.a2a_logger.log_communication(
            source_agent=self.agent_card.agent_id,
            target_agent=sub_agent.agent_card.agent_id,
            communication_type="request",
            protocol=protocol,
            request_id=request_id,
            task=task
        )

        try:
            if use_a2a and hasattr(sub_agent, 'agent_url'):
                from a2a.client import A2AClient
                a2a_client = A2AClient(
                    sub_agent.agent_url,
                    source_agent=self.agent_card.agent_id,
                )
                response = await a2a_client.execute(task, request_id)
                await a2a_client.close()
            else:
                response = await sub_agent.execute(task)

            duration_ms = (time.time() - start_time) * 1000

            self.agent_logger.log_sub_agent_response(
                sub_agent.agent_card.agent_id,
                response.status.value == "success",
                duration_ms
            )
            self.a2a_logger.log_communication(
                source_agent=self.agent_card.agent_id,
                target_agent=sub_agent.agent_card.agent_id,
                communication_type="response",
                protocol=protocol,
                request_id=request_id,
                response={
                    "status": response.status.value,
                    "message": response.message,
                    "has_result": response.result is not None
                },
                duration_ms=duration_ms,
                metadata=response.metadata
            )

            return response

        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            error_msg = str(e)

            self.agent_logger.log_task_error(request_id, error_msg, duration_ms)
            self.a2a_logger.log_communication(
                source_agent=self.agent_card.agent_id,
                target_agent=sub_agent.agent_card.agent_id,
                communication_type="error",
                protocol=protocol,
                request_id=request_id,
                error=error_msg,
                duration_ms=duration_ms
            )
            raise

    def _create_response(
        self,
        status: AgentResponseStatus,
        result: Any,
        message: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        return AgentResponse(
            status=status,
            result=result,
            message=message,
            metadata=metadata or {},
            agent_id=self.agent_card.agent_id
        )

    def _create_success_response(
        self,
        result: Any,
        message: str = "Task completed successfully",
        metadata: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        return self._create_response(
            AgentResponseStatus.SUCCESS,
            result,
            message,
            metadata
        )

    def _create_error_response(
        self,
        error: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        return self._create_response(
            AgentResponseStatus.ERROR,
            None,
            error,
            metadata
        )


# Backward-compatible alias so existing imports of AgentCard still work
AgentCard = AgentMeta
