"""A2A Protocol Client — JSON-RPC 2.0 over HTTP.

Provides both the new A2A methods (send_message, get_task, cancel_task)
and a backward-compatible execute() wrapper that converts the A2A response
back to an AgentResponse.

All calls are logged to the global A2A logger for full trace visibility.
"""

import logging
import time
import uuid
from typing import Any, Dict, Optional

import httpx

from agents.base_agent import AgentResponse, AgentResponseStatus
from utils.a2a_logger import get_a2a_logger
from .models import DataPart

logger = logging.getLogger(__name__)


class A2AClient:
    """A2A Protocol Client — JSON-RPC 2.0."""

    def __init__(
        self,
        agent_url: str,
        timeout: float = 30.0,
        source_agent: str = "a2a_client",
    ):
        self.agent_url = agent_url.rstrip('/')
        self.timeout = timeout
        self.source_agent = source_agent
        self.client = httpx.AsyncClient(timeout=timeout)
        self._agent_card_cache: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # A2A spec methods
    # ------------------------------------------------------------------

    async def get_agent_card(self) -> Dict[str, Any]:
        """Fetch /.well-known/agent.json and log the discovery."""
        a2a_logger = get_a2a_logger()
        request_id = str(uuid.uuid4())
        start_time = time.time()

        a2a_logger.log_communication(
            source_agent=self.source_agent,
            target_agent=self.agent_url,
            communication_type="discovery",
            protocol="a2a_http",
            request_id=request_id,
            task={"action": "GET /.well-known/agent.json"},
        )

        try:
            response = await self.client.get(
                f"{self.agent_url}/.well-known/agent.json"
            )
            response.raise_for_status()
            card = response.json()
            duration_ms = (time.time() - start_time) * 1000

            self._agent_card_cache = card
            agent_name = card.get("name", "unknown")

            a2a_logger.log_communication(
                source_agent=agent_name,
                target_agent=self.source_agent,
                communication_type="discovery_response",
                protocol="a2a_http",
                request_id=request_id,
                response={
                    "status": "ok",
                    "agent_name": agent_name,
                    "version": card.get("version", "?"),
                    "skills": [s.get("id", s.get("name", "?")) for s in card.get("skills", [])],
                    "capabilities": card.get("capabilities", {}),
                },
                duration_ms=duration_ms,
                metadata={
                    "agent_url": self.agent_url,
                    "agent_name": agent_name,
                    "skills_count": len(card.get("skills", [])),
                },
            )

            logger.info(
                "Discovered agent '%s' at %s (%d skills, %.0fms)",
                agent_name, self.agent_url, len(card.get("skills", [])), duration_ms,
            )
            return card

        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            a2a_logger.log_communication(
                source_agent=self.agent_url,
                target_agent=self.source_agent,
                communication_type="discovery_error",
                protocol="a2a_http",
                request_id=request_id,
                error=str(e),
                duration_ms=duration_ms,
            )
            logger.error("Failed to discover agent at %s: %s", self.agent_url, e)
            raise

    async def send_message(
        self,
        payload: Dict[str, Any],
        context_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Send a message/send JSON-RPC request.

        Wraps *payload* in a Message with a DataPart, returns the raw
        Task dict from the server.
        """
        a2a_logger = get_a2a_logger()
        request_id = str(uuid.uuid4())
        message_id = str(uuid.uuid4())
        target_name = (
            self._agent_card_cache.get("name", self.agent_url)
            if self._agent_card_cache else self.agent_url
        )
        start_time = time.time()

        rpc_body = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "message/send",
            "params": {
                "message": {
                    "role": "user",
                    "parts": [{"type": "data", "data": payload}],
                    "message_id": message_id,
                },
            },
        }
        if context_id:
            rpc_body["params"]["context_id"] = context_id

        # Log outgoing request
        payload_summary = _summarize_payload(payload)
        a2a_logger.log_communication(
            source_agent=self.source_agent,
            target_agent=target_name,
            communication_type="request",
            protocol="a2a_http",
            request_id=request_id,
            task={
                "method": "message/send",
                "message_id": message_id,
                "payload_summary": payload_summary,
                **{k: v for k, v in payload.items() if k in ("url",)},
            },
            metadata={"jsonrpc_id": request_id},
        )

        try:
            response = await self.client.post(
                f"{self.agent_url}/",
                json=rpc_body,
            )
            response.raise_for_status()
            rpc_resp = response.json()
            duration_ms = (time.time() - start_time) * 1000

            if "error" in rpc_resp and rpc_resp["error"]:
                err = rpc_resp["error"]
                error_msg = f"JSON-RPC error {err['code']}: {err['message']}"

                a2a_logger.log_communication(
                    source_agent=target_name,
                    target_agent=self.source_agent,
                    communication_type="error",
                    protocol="a2a_http",
                    request_id=request_id,
                    error=error_msg,
                    duration_ms=duration_ms,
                    metadata={"jsonrpc_error_code": err["code"]},
                )
                raise RuntimeError(error_msg)

            result = rpc_resp.get("result", {})

            # Log response with task lifecycle detail
            task_id = result.get("id", "?")
            task_state = result.get("status", {}).get("state", "?")
            artifacts = result.get("artifacts", [])
            artifact_summary = _summarize_artifacts(artifacts)

            a2a_logger.log_communication(
                source_agent=target_name,
                target_agent=self.source_agent,
                communication_type="response",
                protocol="a2a_http",
                request_id=request_id,
                response={
                    "status": task_state,
                    "task_id": task_id,
                    "message": result.get("status", {}).get("message", {}).get("parts", [{}])[0].get("data", {}).get("message", "") if result.get("status", {}).get("message") else "",
                    "has_result": len(artifacts) > 0,
                    "artifact_summary": artifact_summary,
                },
                duration_ms=duration_ms,
                metadata={
                    "task_id": task_id,
                    "task_state": task_state,
                    "artifacts_count": len(artifacts),
                    "jsonrpc_id": request_id,
                },
            )

            logger.info(
                "A2A %s -> %s: task=%s state=%s artifacts=%d (%.0fms)",
                self.source_agent, target_name, task_id[:8],
                task_state, len(artifacts), duration_ms,
            )

            return result

        except httpx.HTTPStatusError as e:
            duration_ms = (time.time() - start_time) * 1000
            error_msg = f"HTTP {e.response.status_code}: {e.response.text[:200]}"
            a2a_logger.log_communication(
                source_agent=target_name,
                target_agent=self.source_agent,
                communication_type="error",
                protocol="a2a_http",
                request_id=request_id,
                error=error_msg,
                duration_ms=duration_ms,
                metadata={"http_status": e.response.status_code},
            )
            raise
        except RuntimeError:
            raise
        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            a2a_logger.log_communication(
                source_agent=target_name,
                target_agent=self.source_agent,
                communication_type="error",
                protocol="a2a_http",
                request_id=request_id,
                error=str(e),
                duration_ms=duration_ms,
            )
            raise

    async def get_task(self, task_id: str) -> Dict[str, Any]:
        """Retrieve a task by ID via tasks/get."""
        rpc_body = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tasks/get",
            "params": {"id": task_id},
        }
        response = await self.client.post(
            f"{self.agent_url}/",
            json=rpc_body,
        )
        response.raise_for_status()
        rpc_resp = response.json()
        if "error" in rpc_resp and rpc_resp["error"]:
            raise RuntimeError(
                f"JSON-RPC error {rpc_resp['error']['code']}: "
                f"{rpc_resp['error']['message']}"
            )
        return rpc_resp.get("result", {})

    async def cancel_task(self, task_id: str) -> Dict[str, Any]:
        """Cancel a task via tasks/cancel."""
        rpc_body = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tasks/cancel",
            "params": {"id": task_id},
        }
        response = await self.client.post(
            f"{self.agent_url}/",
            json=rpc_body,
        )
        response.raise_for_status()
        rpc_resp = response.json()
        if "error" in rpc_resp and rpc_resp["error"]:
            raise RuntimeError(
                f"JSON-RPC error {rpc_resp['error']['code']}: "
                f"{rpc_resp['error']['message']}"
            )
        return rpc_resp.get("result", {})

    # ------------------------------------------------------------------
    # Backward-compatible wrapper
    # ------------------------------------------------------------------

    async def execute(
        self,
        task: Dict[str, Any],
        request_id: Optional[str] = None,
    ) -> AgentResponse:
        """Backward-compatible execute: discovers agent, calls send_message,
        unwraps the Artifact back into an AgentResponse."""
        start_time = time.time()

        try:
            # Step 1: Discover agent (fetch card if not cached)
            if not self._agent_card_cache:
                try:
                    await self.get_agent_card()
                except Exception as e:
                    logger.warning(
                        "Agent discovery failed for %s: %s (proceeding anyway)",
                        self.agent_url, e,
                    )

            # Step 2: Send message
            task_result = await self.send_message(task)
            duration_ms = (time.time() - start_time) * 1000

            # Step 3: Extract AgentResponse from the first artifact's DataPart
            artifacts = task_result.get("artifacts", [])
            if artifacts:
                parts = artifacts[0].get("parts", [])
                for part in parts:
                    if part.get("type") == "data":
                        data = part.get("data", {})
                        return AgentResponse(
                            status=AgentResponseStatus(data.get("status", "error")),
                            result=data.get("result"),
                            message=data.get("message", ""),
                            metadata=data.get("metadata"),
                            agent_id=data.get("agent_id"),
                        )

            # Fallback: check task status
            status_state = task_result.get("status", {}).get("state", "failed")
            if status_state == "completed":
                return AgentResponse(
                    status=AgentResponseStatus.SUCCESS,
                    result=task_result,
                    message="Task completed (no artifact)",
                )
            else:
                return AgentResponse(
                    status=AgentResponseStatus.ERROR,
                    result=None,
                    message=f"Task ended in state: {status_state}",
                )

        except httpx.HTTPStatusError as e:
            duration_ms = (time.time() - start_time) * 1000
            error_msg = f"HTTP {e.response.status_code}: {e.response.text}"
            logger.error("A2A call to %s failed: %s", self.agent_url, error_msg)
            return AgentResponse(
                status=AgentResponseStatus.ERROR,
                result=None,
                message=error_msg,
                metadata={"http_status": e.response.status_code, "duration_ms": duration_ms},
            )
        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            error_msg = str(e)
            logger.error("A2A call to %s failed: %s", self.agent_url, error_msg)
            return AgentResponse(
                status=AgentResponseStatus.ERROR,
                result=None,
                message=error_msg,
                metadata={"duration_ms": duration_ms},
            )

    # ------------------------------------------------------------------
    # Health & lifecycle
    # ------------------------------------------------------------------

    async def health_check(self) -> bool:
        try:
            response = await self.client.get(f"{self.agent_url}/health")
            return response.status_code == 200
        except Exception:
            return False

    async def close(self):
        await self.client.aclose()


# ------------------------------------------------------------------
# Helpers for log summaries
# ------------------------------------------------------------------

def _summarize_payload(payload: Dict[str, Any]) -> str:
    """Create a concise summary of the request payload for logging."""
    parts = []
    if "text" in payload:
        text_val = payload["text"]
        tlen = len(text_val) if isinstance(text_val, str) else "?"
        parts.append(f"text({tlen} chars)")
    if "image_urls" in payload:
        parts.append(f"images({len(payload['image_urls'])})")
    if "url" in payload:
        parts.append(f"url={payload['url']}")
    if "agent_results" in payload:
        ar_keys = list(payload["agent_results"].keys())
        parts.append(f"agent_results=[{', '.join(ar_keys)}]")
    if "content_sample" in payload:
        clen = len(payload["content_sample"]) if isinstance(payload["content_sample"], str) else "?"
        parts.append(f"content_sample({clen} chars)")
    return ", ".join(parts) if parts else f"keys={list(payload.keys())}"


def _summarize_artifacts(artifacts: list) -> str:
    """Create a concise summary of response artifacts for logging."""
    if not artifacts:
        return "none"
    summaries = []
    for art in artifacts:
        name = art.get("name", "?")
        parts = art.get("parts", [])
        data_parts = [p for p in parts if p.get("type") == "data"]
        if data_parts:
            data = data_parts[0].get("data", {})
            status = data.get("status", "?")
            # Extract key result fields
            result = data.get("result", {})
            if isinstance(result, dict):
                safe_key = next(
                    (k for k in ("is_safe", "is_safe_for_children") if k in result),
                    None,
                )
                safe_val = result.get(safe_key) if safe_key else None
                risk = result.get("risk_level", "")
                findings = result.get("findings", [])
                detail_parts = []
                if safe_val is not None:
                    detail_parts.append(f"safe={safe_val}")
                if risk:
                    detail_parts.append(f"risk={risk}")
                if findings:
                    detail_parts.append(f"findings={len(findings)}")
                detail = ", ".join(detail_parts)
                summaries.append(f"{name}(status={status}, {detail})")
            else:
                summaries.append(f"{name}(status={status})")
        else:
            summaries.append(f"{name}({len(parts)} parts)")
    return "; ".join(summaries)
